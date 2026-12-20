"""CUDA velocity sweep and local refinement for weighted PSF maps."""
from __future__ import annotations

import ctypes as ct

import numpy as np


_SOURCE = r'''
extern "C" __global__
void clean_frame(const float *input, float *out, int w, int h, float median, float cut) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=w*h) return;
    float v=input[p]-median;
    if (v>cut && p>=w && p<w*(h-1) && p%w>0 && p%w<w-1) {
        float wing=fmaxf(fmaxf(input[p-w],input[p+w]),fmaxf(input[p-1],input[p+1]));
        if (wing-median < .2f*v) v=0;
    }
    out[p]=v;
}

// Separable zero-padded Gaussian. Accumulate in double and round to
// float32 after each axis, like scipy.ndimage.gaussian_filter.
extern "C" __global__
void convolve(const float *input, float *out, const double *g, int radius,
              int w, int h, int vertical) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=w*h) return;
    int i=vertical ? p/w : p%w;
    int stride=vertical ? w : 1, length=vertical ? h : w;
    double sum=g[radius]*input[p];
    for (int d=radius; d>0; --d) {
        double left=i>=d ? input[p-stride*d] : 0;
        double right=i+d<length ? input[p+stride*d] : 0;
        sum+=(left+right)*g[radius-d];
    }
    out[p]=(float)sum;
}

// Each thread owns a reference pixel. The table includes bounds for the
// entire path, so a shifted linear index can never wrap around a row.
extern "C" __global__
void sweep(const float *cube, const int *table, float *best, int *winner,
           int w, int h, int n, int count) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= w*h) return;
    int y = p/w, x = p-y*w;
    float high = best[p];
    int index = winner[p];
    for (int i=0; i<count; ++i) {
        const int *row = table+i*(n+5);
        if (x<row[0] || y<row[1] || x>=row[2] || y>=row[3]) continue;
        float sum = 0;
        #pragma unroll 4
        for (int k=0; k<n; ++k) sum += cube[p+row[5+k]];
        if (sum>high) {
            high = sum;
            index = row[4];
        }
    }
    best[p] = high;
    winner[p] = index;
}

// Evaluate the same 3x3 quadratic interpolation as the CPU. All neighbors
// must have PSF support. Negative infinity denotes an invalid map sample.
__device__ double evaluate(const float *cube, const double *time_weight,
                           int w, int h, int n, const double *state) {
    double total=0, peak=-1.e300, weight=0;
    for (int k=0; k<n; ++k) {
        double x=state[0]+state[2]*time_weight[k];
        double y=state[1]+state[3]*time_weight[k];
        int ix=__double2int_rn(x), iy=__double2int_rn(y);
        if (ix<1 || ix>=w-1 || iy<1 || iy>=h-1) return -1.e300;
        x-=ix; y-=iy;
        double wx[3]={x*(x-1)*.5, 1-x*x, x*(x+1)*.5};
        double wy[3]={y*(y-1)*.5, 1-y*y, y*(y+1)*.5};
        double val=0;
        #pragma unroll
        for (int j=0; j<3; ++j) {
            #pragma unroll
            for (int i=0; i<3; ++i) {
                float a=cube[(k*h+iy+j-1)*w+ix+i-1];
                if (!isfinite(a)) return -1.e300;
                val+=wy[j]*wx[i]*a;
            }
        }
        total+=val;
        if (val>peak) {
            peak=val;
            weight=time_weight[n+k];
        }
    }
    return fmin(total, 1.5*(total-peak)/sqrt(fmax(1.e-12, 1-weight*weight)));
}

// One warp per seed. Lanes 0..8 evaluate the center and eight axis steps.
// Strict comparison in stencil order preserves the CPU tie break.
extern "C" __global__
void refine(const float *cube, const double *time_weight, double *records,
            int w, int h, int n, int count) {
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (id>=count) return;
    int lane=threadIdx.x%32;
    double *out=records+id*5;
    double state[4]={out[0], out[1], out[2], out[3]};
    double high=-1.e300;
    for (double step=1; step>=.25; step*=.5) {
        double trial[4];
        for (int i=0; i<4; ++i) {
            double d=(i<2 ? step : 2*step);
            trial[i]=state[i]+(lane==i+1 ? d : lane==i+5 ? -d : 0);
        }
        double val=lane<9 ? evaluate(cube,time_weight,w,h,n,trial) : -1.e300;
        high=__shfl_sync(0xffffffff,val,0);
        int winner=0;
        for (int j=1; j<9; ++j) {
            double s=__shfl_sync(0xffffffff,val,j);
            if (s>high) { high=s; winner=j; }
        }
        for (int i=0; i<4; ++i)
            state[i]=__shfl_sync(0xffffffff,trial[i],winner);
    }
    if (lane==0) {
        for (int i=0; i<4; ++i) out[i]=state[i];
        out[4]=high;
    }
}
'''


class CudaSweep:
    """The caller owns the driver scope, including all temporary allocations."""

    def __init__(self, gpu, shape):
        if np.prod(shape) >= 2**31:
            raise ValueError("CUDA requires fewer than 2**31 samples. Use smaller tiles.")
        self.gpu = gpu
        self.shape = shape
        n, h, w = shape
        self.cube = gpu.alloc(4*n*h*w)
        self.scores = gpu.alloc(4*h*w)
        self.indices = gpu.alloc(4*h*w)
        self.coefficients = None

    def filter_frame(self, image, out, baseline, cut, kernel):
        # Reuse the sweep outputs as temporary planes before loading maps.
        gpu = self.gpu
        h, w = image.shape
        if self.coefficients is None:
            # Maximum allowed FWHM is 20 px, giving a radius of 34.
            self.coefficients = gpu.alloc(69*8)
        if len(kernel) > 69:
            raise ValueError("Gaussian kernel too large")
        gpu.put(self.cube, np.ascontiguousarray(image, dtype=np.float32))
        gpu.put(self.coefficients, kernel)
        gpu.launch('clean_frame', w*h, self.cube, self.scores, w, h,
                   ct.c_float(baseline), ct.c_float(cut))
        args = (self.coefficients, len(kernel)//2, w, h)
        gpu.launch('convolve', w*h, self.scores, self.indices, *args, 1)
        gpu.launch('convolve', w*h, self.indices, self.scores, *args, 0)
        gpu.get(out, self.scores)

    def sweep(self, maps, dt, delta, checkpoint=None):
        n, h, w = self.shape
        if len(delta) >= 2**31:
            raise ValueError("Too many CUDA velocity vectors")
        gpu = self.gpu
        best = np.full((h, w), -np.inf, np.float32)
        ids = np.zeros((h, w), np.int32)
        scores, indices = self.scores, self.indices
        gpu.put(self.cube, maps)
        gpu.put(scores, best)
        gpu.put(indices, ids)
        # Bound display-GPU launch time and avoid a full velocities x frames
        # table for broad searches. Keep original indices across batches.
        batch = min(len(delta), 4096, max(1, 1_200_000_000//(n*h*w)))
        table = gpu.alloc(batch*(n+5)*4)
        base = np.arange(n, dtype=np.int64)*(h*w)
        for start in range(0, len(delta), batch):
            if checkpoint:
                checkpoint()
            block = delta[start:start+batch]
            keep = np.flatnonzero((np.abs(block) <= [w+1, h+1]).all(axis=1))
            if not len(keep):
                continue
            shift = np.rint(dt[None, :, None]*block[keep, None]).astype(np.int64)
            rows = np.empty((len(keep), n+5), np.int32)
            rows[:, :2] = -shift.min(axis=1)
            rows[:, 2:4] = [w, h]-shift.max(axis=1)
            rows[:, 4] = start+keep
            rows[:, 5:] = base+shift[:, :, 0]+w*shift[:, :, 1]
            gpu.put(table, rows)
            gpu.launch('sweep', h*w, self.cube, table, scores, indices, w, h, n, len(rows))
        gpu.get(best, scores)
        gpu.get(ids, indices)
        return best, ids

    def refine(self, dt, weights, seeds):
        gpu = self.gpu
        n, h, w = self.shape
        params = np.concatenate((dt, weights)).astype(np.float64, copy=False)
        records = np.zeros((len(seeds), 5), np.float64)
        records[:, :4] = seeds
        device_params = gpu.alloc(params.nbytes)
        device_rows = gpu.alloc(records.nbytes)
        gpu.put(device_params, params)
        gpu.put(device_rows, records)
        gpu.launch('refine', len(seeds)*32, self.cube, device_params, device_rows,
                   w, h, n, len(seeds))
        gpu.get(records, device_rows)
        return records[:, :4], records[:, 4]
