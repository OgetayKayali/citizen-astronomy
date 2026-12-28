// CAst host for the PhysicsEngine black hole lab (apps/blackhole/main.cpp).
// Settings, Renderer, metadata, movie export and the interactive frame step are
// the lab's own code; only the ImGui panel and GLFW window are replaced, and the
// embedded ESO panorama is replaced by CAst's Milky Way texture.
#include "blackhole/geodesic.hpp"
#include "blackhole/kerr.hpp"
#include "gl_loader.hpp"
#include "frame_export.hpp"
#include "shaders.hpp"
#include "path_shaders.hpp"
#include "art_shaders.hpp"
#include "flow_renderer.hpp"
#include "camera_path.hpp"
#include "movie_export.hpp"
#include <GLFW/glfw3.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#define CAST_API extern "C" __declspec(dllexport)

GLFWglproc glfwGetProcAddress(char const* name) {
    auto proc=reinterpret_cast<GLFWglproc>(wglGetProcAddress(name));
    auto value=reinterpret_cast<std::intptr_t>(proc);
    if(value==0 || value==1 || value==2 || value==3 || value==-1) {
        static HMODULE library=LoadLibraryA("opengl32.dll");
        proc=library?reinterpret_cast<GLFWglproc>(GetProcAddress(library,name)):nullptr;
    }
    return proc;
}
double glfwGetTime() {
    static auto const start=std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
}

namespace {
constexpr float pi=static_cast<float>(blackhole::pi);
char const* const skyCredit="Milky Way: ESA Gaia Sky 2020";
std::string skyCreditDetail="CAst Milky Way texture";
std::string starCatalogNote;
struct Settings {
    // CAst: the opening shot sits close and low, tilted, with the hole off-center.
    float distance=30, inclination=84, yaw=0, fov=55, outer=24;
    float pan=-5,tilt=0,roll=-14,cameraSmoothing=.18f,moveSpeed=15;
    float mass=100, speed=1200, temperature=6500, exposure=1.0f, bloom=.6f, streak=.35f;
    float scale=.75f, orbitSpeed=3;
    float uiScale=1;
    float spin=.6f;
    int metric=1;
    int quality=1, samples=1, background=0;
    bool fluid=true;
    bool volume=true;
    float thickness=.006f,opacity=8.f;
    int flowGrid=256,flowView=0;
    int flowBackend=0;
    float viscosity=.08f,stirring=.4f;
    float detailContrast=2.f,doppler=.5f,gasDetail=1.f;
    float outerFade=.35f;
    bool milkyWay=true,cinematicGrade=true,particles=true;
    float skyBrightness=.48f,skyRotation=-65.f,particleStrength=1.f;
    float particleBrightness=1.f,particleSize=1.f,particleSizeVariety=1.f,particleLifetime=1.f,particleWhiteness=0.f;
    float skyContrast=1.6f,skySaturation=1.6f,skyBlackPoint=.04f,skyWarmth=0.f,skyDetail=1.f;
    bool stars=true;
    float starBrightness=1.6f,starDensity=1.f,starSize=.85f,starColor=.7f,starFollow=.5f;
    bool starCatalog=true;
    float starMagnitudeLimit=7.f;
    float spaceBlend=1.f;
    bool physical=false, disk=true, delays=true, play=true, orbit=false;
    // CAst: the fast renderer, see path_shaders.hpp. Memory in MiB.
    bool fastPaths=true,ringPass=true,pathRefine=true,pathFail=false; // pathFail: tests the fallback
    int pathSteps=16,pathSpacing=4;
    // CAst: the Artistic version's painted disk, see art_shaders.hpp. haze: glow over the shadow.
    bool artistic=false;
    float artInner=4.4f,artFibers=1,artWisps=1,artHeat=.86f,artSharpness=1,artBaseSharpness=.5f,warmGlow=.7f,vignette=.18f,film=1,lensGlow=.03f,lensHaze=1.25f,lensFog=85,wideFrom=60,grain=.018f,artThinning=1,artSolid=2.6f,artTail=.95f,artFall=.86f,filmGold=1,goldLight=.45f,skySoftness=2.5f,haze=.06f;
    float ignition=0; // Only while the entrance plays, see Entrance.
    float pathMemory=768,pathTolerance=.25f,pathQuickStep=.04f,pathStepSpan=.01f;
};
blackhole_view::CameraPose cameraPose(Settings const& s) {return {s.distance,s.inclination,s.yaw,s.fov,s.pan,s.tilt,s.roll};}
float cameraMinimum(Settings const& s) {return blackhole_view::cameraMinimum(s.metric==1?s.spin:0);}
float cameraHorizon(Settings const& s) {return blackhole_view::cameraHorizon(s.metric==1?s.spin:0);}
void applyCamera(Settings& s,blackhole_view::CameraPose p) {
    s.distance=p.distance;s.inclination=p.inclination;s.yaw=p.yaw;s.fov=p.fov;s.pan=p.pan;s.tilt=p.tilt;s.roll=p.roll;
}
// CAst: the scene each version opens with.
Settings openingScene(bool artistic) {
    Settings s;s.artistic=artistic;
    if(!artistic) return s;
    s.distance=47;s.inclination=84.5f;s.fov=36;s.pan=-2;s.roll=-10;
    s.thickness=.007f;s.opacity=1.2f;s.outer=23;s.particles=false;
    // As dark a sky as in the film: beside something this bright, stars hardly show.
    s.exposure=1;s.bloom=.7f;s.streak=.04f;s.haze=1;s.vignette=.4f;s.skyBrightness=.006f;s.skyDetail=.3f;s.skyBlackPoint=.06f;s.starBrightness=.22f;s.starSize=1;s.speed=2400;
    s.pathSteps=10;s.pathStepSpan=.02f; // As good as finer steps here: the layers are averaged over each.
    return s;
}
float ease(float from,float to,float x) {x=std::clamp((x-from)/(to-from),0.f,1.f);return x*x*(3-2*x);}
// How much the view is a close one: 0 at the opening view, 1 where the disk fills it.
float nearness(Settings const& s) {return 1-ease(8,13,s.distance*std::tan(s.fov*pi/360));}
// Is the disk drawn from the fluid solver?
bool usesFlow(Settings const& s) {return s.fluid && s.disk && !s.artistic;}
void resetScene(Settings& settings,double& time) {
    float uiScale=settings.uiScale;
    settings=openingScene(settings.artistic);settings.uiScale=uiScale;time=0;
}
GLuint shader(GLenum type,char const* text) {
    GLuint s=gl_create_shader(type); gl_shader_source(s,1,&text,nullptr); gl_compile_shader(s);
    GLint ok=0; gl_get_shader_iv(s,GL_COMPILE_STATUS,&ok);
    if(!ok) { char log[8192]{}; gl_get_shader_info_log(s,sizeof(log),nullptr,log); gl_delete_shader(s); throw std::runtime_error(log); }
    return s;
}
GLuint program(char const* fragment,char const* vertexSource=blackhole_view::vertex) {
    GLuint v=shader(GL_VERTEX_SHADER,vertexSource),f=shader(GL_FRAGMENT_SHADER,fragment),p=gl_create_program();
    gl_attach_shader(p,v); gl_attach_shader(p,f); gl_link_program(p); gl_delete_shader(v); gl_delete_shader(f);
    GLint ok=0; gl_get_program_iv(p,GL_LINK_STATUS,&ok);
    if(!ok) { char log[8192]{}; gl_get_program_info_log(p,sizeof(log),nullptr,log); gl_delete_program(p); throw std::runtime_error(log); }
    return p;
}
void uniform(GLuint p,char const* name,float x) { gl_uniform_1f(gl_get_uniform_location(p,name),x); }
void uniform(GLuint p,char const* name,int x) { gl_uniform_1i(gl_get_uniform_location(p,name),x); }
void vector(GLuint p,char const* name,blackhole::Vec3 v) {
    gl_uniform_3f(gl_get_uniform_location(p,name),static_cast<float>(v.x),static_cast<float>(v.y),static_cast<float>(v.z));
}
struct Target {
    GLuint fbo=0,texture=0; int width=0,height=0;
    Target() { gl_gen_framebuffers(1,&fbo); glGenTextures(1,&texture); }
    Target(Target const&)=delete; Target& operator=(Target const&)=delete;
    ~Target() { gl_delete_framebuffers(1,&fbo); glDeleteTextures(1,&texture); }
    void resize(int w,int h) {
        if(w==width && h==height) return;
        width=w; height=h; glBindTexture(GL_TEXTURE_2D,texture);
        glTexImage2D(GL_TEXTURE_2D,0,0x881A,w,h,0,GL_RGBA,GL_FLOAT,nullptr); // RGBA16F
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR); glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,0x812F); glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,0x812F);
        gl_bind_framebuffer(GL_FRAMEBUFFER,fbo); gl_framebuffer_texture_2d(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,texture,0);
        if(gl_check_framebuffer_status(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE) throw std::runtime_error("Floating-point framebuffer unavailable.");
    }
    void bind() const { gl_bind_framebuffer(GL_FRAMEBUFFER,fbo); glViewport(0,0,width,height); }
};
// Free video memory in bytes, 0 if the driver does not say.
size_t freeVideoMemory() {
    GLint free[4]{};while(glGetError()!=GL_NO_ERROR) {}
    glGetIntegerv(0x9049,free); // NVIDIA, KiB
    if(glGetError()!=GL_NO_ERROR || free[0]<=0) {free[0]=0;glGetIntegerv(0x87FC,free);if(glGetError()!=GL_NO_ERROR)free[0]=0;} // AMD
    return size_t(std::max(free[0],0))*1024;
}
// Sixteen-fold anisotropic filtering of the bound texture, where available.
void anisotropic(float limit=16) {
    GLfloat most=0;glGetFloatv(0x84FF,&most);
    if(glGetError()==GL_NO_ERROR && most>1) glTexParameterf(GL_TEXTURE_2D,0x84FE,std::min(most,limit));
}
void texture(GLuint id,int slot) { gl_active_texture(0x84C0+slot); glBindTexture(GL_TEXTURE_2D,id); }
// Replaces the lab's embedded-JPEG SkyTexture with CAst's equatorial Milky Way,
// uploaded with the same sRGB decode, wrapping and mipmapped filtering.
class CastSky {
    GLuint texture_=0; int width_=0,height_=0;
public:
    CastSky()=default;
    CastSky(CastSky const&)=delete;
    CastSky& operator=(CastSky const&)=delete;
    ~CastSky() { if(texture_) glDeleteTextures(1,&texture_); }
    bool ready() const {return texture_!=0;}
    float width() const {return static_cast<float>(width_);}
    void set(unsigned char const* rgb,int width,int height) {
        GLint limit=0;glGetIntegerv(GL_MAX_TEXTURE_SIZE,&limit);
        if(width>limit || height>limit) throw std::runtime_error("The Milky Way texture exceeds this GPU's texture size limit.");
        using GenerateMipmap=void(APIENTRY*)(GLenum);
        auto generate=reinterpret_cast<GenerateMipmap>(glfwGetProcAddress("glGenerateMipmap"));
        if(!generate) throw std::runtime_error("Texture mipmaps unavailable.");
        if(!texture_) glGenTextures(1,&texture_);
        gl_active_texture(0x84C5);glBindTexture(GL_TEXTURE_2D,texture_);
        glPixelStorei(GL_UNPACK_ALIGNMENT,1);
        glTexImage2D(GL_TEXTURE_2D,0,0x8C41,width,height,0,GL_RGB,GL_UNSIGNED_BYTE,rgb);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,0x812F);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
        anisotropic();
        generate(GL_TEXTURE_2D);
        width_=width;height_=height;
        skyCreditDetail="CAst Milky Way texture | "+std::to_string(width)+"x"+std::to_string(height);
    }
    GLuint get() const {return texture_;}
};
// CAst: fine structure of the Milky Way, one channel, built in Python from Sky Atlas's tiles.
class SkyDetail {
    GLuint texture_=0; int width_=0;
public:
    SkyDetail()=default;
    SkyDetail(SkyDetail const&)=delete;
    SkyDetail& operator=(SkyDetail const&)=delete;
    ~SkyDetail() { if(texture_) glDeleteTextures(1,&texture_); }
    bool ready() const {return texture_!=0;}
    float width() const {return static_cast<float>(width_);}
    GLuint get() const {return texture_;}
    // False if it does not fit this GPU comfortably; a smaller one may.
    bool set(unsigned char const* values,int width,int height) {
        GLint limit=0;glGetIntegerv(GL_MAX_TEXTURE_SIZE,&limit);
        size_t bytes=size_t(width)*height*4/3,free=freeVideoMemory();
        if(width>limit || height>limit || (free>0 && bytes>free/4)) return false;
        while(glGetError()!=GL_NO_ERROR) {}
        if(!texture_) glGenTextures(1,&texture_);
        gl_active_texture(0x84C0+10);glBindTexture(GL_TEXTURE_2D,texture_);
        glPixelStorei(GL_UNPACK_ALIGNMENT,1);
        glTexImage2D(GL_TEXTURE_2D,0,0x8229,width,height,0,GL_RED,GL_UNSIGNED_BYTE,values); // R8
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_REPEAT);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,0x812F);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
        anisotropic();
        reinterpret_cast<void(APIENTRY*)(GLenum)>(glfwGetProcAddress("glGenerateMipmap"))(GL_TEXTURE_2D);
        gl_active_texture(0x84C0);
        if(glGetError()!=GL_NO_ERROR) {glDeleteTextures(1,&texture_);texture_=0;return false;}
        width_=width;return true;
    }
};
// Real catalog stars bucketed on an equal-angle cube map (built in Python).
// cells: RG32F (offset, count) per cell, 6*grid by grid texels. stars: RGBA32F
// (equatorial unit vector, V magnitude) and RGBA8 sRGB color, in rows of 4096.
class StarCatalog {
    GLuint textures_[3]={0,0,0}; int grid_=0,count_=0;
    static void nearest() {
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,0x812F);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,0x812F);
    }
public:
    static constexpr int rowWidth=4096;
    StarCatalog()=default;
    StarCatalog(StarCatalog const&)=delete;
    StarCatalog& operator=(StarCatalog const&)=delete;
    ~StarCatalog() { clear(); }
    void clear() { if(textures_[0]) glDeleteTextures(3,textures_); textures_[0]=textures_[1]=textures_[2]=0; grid_=count_=0; }
    bool ready() const {return textures_[0]!=0;}
    int grid() const {return grid_;}
    int count() const {return count_;}
    void set(float const* cells,int grid,float const* stars,unsigned char const* colors,int count) {
        if(grid<=0 || count<=0) { clear(); return; }
        int rows=(count+rowWidth-1)/rowWidth;
        GLint limit=0;glGetIntegerv(GL_MAX_TEXTURE_SIZE,&limit);
        if(6*grid>limit || rows>limit) throw std::runtime_error("The star catalog exceeds this GPU's texture size limit.");
        std::vector<float> paddedStars(static_cast<size_t>(rows)*rowWidth*4,0.f);
        std::vector<unsigned char> paddedColors(static_cast<size_t>(rows)*rowWidth*4,0);
        std::copy(stars,stars+static_cast<size_t>(count)*4,paddedStars.begin());
        std::copy(colors,colors+static_cast<size_t>(count)*4,paddedColors.begin());
        if(!textures_[0]) glGenTextures(3,textures_);
        gl_active_texture(0x84C6);glPixelStorei(GL_UNPACK_ALIGNMENT,1);
        glBindTexture(GL_TEXTURE_2D,textures_[0]);
        glTexImage2D(GL_TEXTURE_2D,0,0x8230,6*grid,grid,0,0x8227,GL_FLOAT,cells); // RG32F, RG
        nearest();
        glBindTexture(GL_TEXTURE_2D,textures_[1]);
        glTexImage2D(GL_TEXTURE_2D,0,0x8814,rowWidth,rows,0,GL_RGBA,GL_FLOAT,paddedStars.data()); // RGBA32F
        nearest();
        glBindTexture(GL_TEXTURE_2D,textures_[2]);
        glTexImage2D(GL_TEXTURE_2D,0,0x8C43,rowWidth,rows,0,GL_RGBA,GL_UNSIGNED_BYTE,paddedColors.data()); // SRGB8_ALPHA8
        nearest();
        gl_active_texture(0x84C0);
        grid_=grid;count_=count;
    }
    void bind() const { for(int i=0;i<3;++i) texture(textures_[i],6+i); gl_active_texture(0x84C0); }
};
// CAst: a tiling noise for the fine gas streaks: six octaves of gradient noise, bent by
// their own low octaves so that it has curls and wisps rather than even speckle.
class GasNoise {
    static constexpr int size=1024;
    GLuint texture_=0;
    bool fibers_=false;
    static float gradient(float x,float y,int period,unsigned seed) {return gradient(x,y,period,period,seed);}
    static float gradient(float x,float y,int across,int period,unsigned seed) {
        float fx=std::floor(x),fy=std::floor(y);int ix=int(fx),iy=int(fy);x-=fx;y-=fy;
        auto corner=[&](int cx,int cy) {
            unsigned h=unsigned(((ix+cx)%across+across)%across)*374761393u+unsigned(((iy+cy)%period+period)%period)*668265263u+seed*2246822519u;
            h=(h^(h>>13))*1274126177u;h^=h>>16;
            float angle=float(h&65535u)*(2*pi/65536);
            return std::cos(angle)*(x-cx)+std::sin(angle)*(y-cy);
        };
        auto ease=[](float t) {return t*t*t*(t*(t*6-15)+10);};
        float u=ease(x),v=ease(y),a=corner(0,0),b=corner(1,0),c=corner(0,1),d=corner(1,1);
        return (a+(b-a)*u)*(1-v)+(c+(d-c)*u)*v;
    }
public:
    // fibers: for the painted disk, long in x at every scale instead of even.
    explicit GasNoise(bool fibers=false):fibers_(fibers) {}
    GasNoise(GasNoise const&)=delete;GasNoise& operator=(GasNoise const&)=delete;
    ~GasNoise() {if(texture_) glDeleteTextures(1,&texture_);}
    GLuint get() {
        if(texture_) return texture_;
        std::vector<float> values(size*size);
        auto rows=[&](int from,int to) {
            for(int j=from;j<to;++j) for(int i=0;i<size;++i) {
                float x=float(i)/size,y=float(j)/size;
                float bx=.05f*gradient(x*4,y*4,4,11)+.02f*gradient(x*9,y*9,9,12),by=.05f*gradient(x*4,y*4,4,13)+.02f*gradient(x*9,y*9,9,14);
                float sum=0,amplitude=1;int period=5;
                if(fibers_) {
                    float bend=.035f*gradient(x*3,y*3,3,21)+.012f*gradient(x*6,y*8,6,8,22);
                    int const along[]={4,5,7,9,12,16};
                    for(int octave=0;octave<6;++octave) {
                        sum+=amplitude*gradient((x+.37f*octave)*along[octave],(y+bend)*period,along[octave],period,unsigned(30+octave));
                        amplitude*=.72f;period*=2;
                    }
                    values[size_t(j)*size+i]=sum;continue;
                }
                for(int octave=0;octave<6;++octave) {sum+=amplitude*gradient((x+bx)*period,(y+by)*period,period,unsigned(octave));amplitude*=.62f;period*=2;}
                values[size_t(j)*size+i]=sum;
            }
        };
        std::vector<std::thread> workers;
        for(int k=0;k<4;++k) workers.emplace_back(rows,k*size/4,(k+1)*size/4);
        for(auto& worker:workers) worker.join();
        double mean=0,square=0;for(float v:values) {mean+=v;square+=double(v)*v;}
        mean/=values.size();double spread=std::sqrt(square/values.size()-mean*mean);
        std::vector<unsigned short> texels(values.size()*2); // Standard deviation .14 around .5, and its square.
        for(size_t i=0;i<values.size();++i) {
            double v=std::clamp(.5+.14*(values[i]-mean)/spread,0.,1.);
            texels[2*i]=static_cast<unsigned short>(v*65535+.5);texels[2*i+1]=static_cast<unsigned short>(v*v*65535+.5);
        }
        glGenTextures(1,&texture_);gl_active_texture(0x84C0);glBindTexture(GL_TEXTURE_2D,texture_);glPixelStorei(GL_UNPACK_ALIGNMENT,1);
        glTexImage2D(GL_TEXTURE_2D,0,0x822C,size,size,0,0x8227,0x1403,texels.data()); // RG16, unsigned short
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_REPEAT);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
        anisotropic(8);
        reinterpret_cast<void(APIENTRY*)(GLenum)>(glfwGetProcAddress("glGenerateMipmap"))(GL_TEXTURE_2D);
        return texture_;
    }
};
#include "path_renderer.hpp"
// CAst: the painted disk as a texture over (azimuth, log radius), redrawn when it changes.
class ArtDisk {
    Target target_;GLuint program_=0;std::vector<float> key_;
public:
    ArtDisk()=default;ArtDisk(ArtDisk const&)=delete;ArtDisk& operator=(ArtDisk const&)=delete;
    ~ArtDisk() {if(program_) gl_delete_program(program_);}
    static float first(Settings const& s) {return std::log(s.artInner*.93f);}
    static float span(Settings const& s) {return std::max(.05f,std::log(s.outer)-first(s));}
    GLuint get() const {return target_.texture;}
    // Leaves a framebuffer and program of its own bound.
    void draw(Settings const& s,double time,GasNoise& fibers,GasNoise& tears) {
        float spin=s.metric==1?s.spin:0;
        std::vector<float> key{float(time),spin,s.artInner,s.outer,s.artFibers,s.artWisps,s.artThinning*s.film,s.artSolid,s.artTail,s.artFall};
        if(target_.texture && key==key_) return;
        if(!program_) program_=program(blackhole_view::artFragment.c_str());
        int const width=4096,height=2048;
        gl_active_texture(0x84C0);target_.resize(width,height);target_.bind();
        gl_use_program(program_);uniform(program_,"fiberNoise",0);uniform(program_,"tearNoise",1);
        GLuint tearing=tears.get(),strands=fibers.get();texture(tearing,1);texture(strands,0);
        uniform(program_,"artInner",s.artInner);uniform(program_,"artOuter",s.outer);uniform(program_,"spin",spin);
        uniform(program_,"artFibers",s.artFibers);uniform(program_,"artWisps",s.artWisps);uniform(program_,"artSolid",s.artSolid);uniform(program_,"artTail",s.artTail);uniform(program_,"artFall",s.artFall);uniform(program_,"artThinning",s.artThinning*s.film);uniform(program_,"timeRg",float(time));
        gl_uniform_2f(gl_get_uniform_location(program_,"texel"),1.f/width,span(s)/height);
        glDrawArrays(GL_TRIANGLES,0,3);
        gl_active_texture(0x84C0);glBindTexture(GL_TEXTURE_2D,target_.texture);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_REPEAT);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,0x812F);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
        anisotropic(8);
        reinterpret_cast<void(APIENTRY*)(GLenum)>(glfwGetProcAddress("glGenerateMipmap"))(GL_TEXTURE_2D);
        key_=key;
    }
};
struct Renderer {
    GLuint ray=program(blackhole_view::rayFragment.c_str()),ring=program(blackhole_view::ringFragment.c_str(),blackhole_view::ringVertex.c_str()),glowDown=program(blackhole_view::glowDownFragment),glowUp=program(blackhole_view::glowUpFragment),
        streak=program(blackhole_view::streakFragment),post=program(blackhole_view::postFragment),vao=0;
    static constexpr int glowLevels=9;
    Target scene,glow[glowLevels],streakA,streakB;
    CastSky sky;
    SkyDetail skyDetail;
    GasNoise gasNoise,fiberNoise{true};
    ArtDisk artDisk;
    StarCatalog stars;
    std::unique_ptr<blackhole_view::FlowTexture> flow;
    std::unique_ptr<PathRenderer> paths;
    // Frames of at least this many pixels failed in the fast renderer (0: it cannot
    // run here) and stay with the ray marcher.
    double pathsFailedAt=1e18;
    std::string pathsError;
    float fastActive=0,fastMemory=0; // Reported: drew the last frame, MiB in use.
    double lastFlowTime=-1;
    bool solverFellBack=false;int gridUsed=128;
    bool flowReady(double time) const {return flow && flow->ready(time);}
    void prepareFlow(Settings const& s,double time,bool synchronous) {
        if(!usesFlow(s)) return;
        blackhole::FlowConfig config;
        // CAst: where the GPU solver is unavailable, the finest grid would take minutes.
        if(solverFellBack && s.flowBackend!=0) solverFellBack=false;
        gridUsed=solverFellBack?std::min(s.flowGrid,128):s.flowGrid;
        config.radial=gridUsed;config.azimuthal=gridUsed*2;config.spin=s.metric==1?s.spin:0;
        config.inner=blackhole::kerrIsco(config.spin);config.outer=s.outer;config.alpha=std::min<double>(s.viscosity,.3);config.stirring=s.stirring;
        if(!flow) flow=std::make_unique<blackhole_view::FlowTexture>();
        flow->update(config,time,synchronous,time<lastFlowTime,s.flowBackend);lastFlowTime=time;
        if(s.flowBackend==0 && !flow->usingGpu()) solverFellBack=true;
    }
    Renderer() { gl_gen_vertex_arrays(1,&vao); }
    ~Renderer() { gl_delete_vertex_arrays(1,&vao); gl_delete_program(ray); gl_delete_program(ring); gl_delete_program(glowDown); gl_delete_program(glowUp); gl_delete_program(streak); gl_delete_program(post); }
    // Uniforms shared by the scene pass and the photon ring pass; p must be in use.
    void setTraceUniforms(GLuint p,Settings const& s,double time,int w,int h,int diagnostic) {
        float yaw=s.yaw*pi/180,inc=s.inclination*pi/180;
        vector(p,"outward",blackhole::cameraOutward(yaw,inc));
        vector(p,"rightAxis",{std::cos(yaw),0,-std::sin(yaw)});
        vector(p,"upAxis",{-std::cos(inc)*std::sin(yaw),std::sin(inc),-std::cos(inc)*std::cos(yaw)});
        auto view=blackhole_view::cameraFrame(cameraPose(s));
        vector(p,"viewForward",{view.forward.x,view.forward.y,view.forward.z});
        vector(p,"viewRight",{view.right.x,view.right.y,view.right.z});
        vector(p,"viewUp",{view.up.x,view.up.y,view.up.z});
        gl_uniform_2f(gl_get_uniform_location(p,"resolution"),static_cast<float>(w),static_cast<float>(h));
        uniform(p,"distanceRg",s.distance); uniform(p,"fov",s.fov*pi/180); uniform(p,"outerRadius",s.outer);
        double a=s.metric==1?static_cast<double>(s.spin):0;
        uniform(p,"metric",s.metric); uniform(p,"spin",static_cast<float>(a));
        uniform(p,"innerRadius",s.artistic?s.artInner*.93f:static_cast<float>(blackhole::kerrIsco(a)));
        uniform(p,"cameraLapse",static_cast<float>(std::sqrt(std::max(1e-8,1-2*s.distance/(s.distance*s.distance+a*a*std::cos(inc)*std::cos(inc))))));
        uniform(p,"timeRg",static_cast<float>(time)); uniform(p,"temperature",s.temperature);
        uniform(p,"stepSize",s.quality==0?.04f:s.quality==1?.02f:.01f);
        uniform(p,"physical",static_cast<int>(s.physical)); uniform(p,"backgroundMode",s.background);
        uniform(p,"diskEnabled",static_cast<int>(s.disk)); uniform(p,"delays",static_cast<int>(s.delays));
        uniform(p,"samples",s.samples); uniform(p,"diagnostic",diagnostic);
        uniform(p,"fluidModel",s.fluid?1:0);uniform(p,"fluidEnabled",0);
        uniform(p,"radialProfile",4);uniform(p,"fluidHistory",2);uniform(p,"tracerHistory",3);
        uniform(p,"detailContrast",s.detailContrast);uniform(p,"dopplerStrength",s.doppler);
        uniform(p,"outerFade",s.outerFade);
        // Pixels around the critical curve that get more samples. In the Artistic version
        // the ring is the image of a disk far outside it, so it lies farther out.
        float shadow=5.2f/s.distance/std::tan(s.fov*pi/360)*h*.5f;
        uniform(p,"ringReach",s.artistic?std::clamp(.045f*shadow,3.f,20.f):3.f);uniform(p,"ringLeast",s.artistic?4.f:1.f);
        uniform(p,"artistic",s.artistic?1:0);uniform(p,"artDisk",0);uniform(p,"artInner",s.artInner);// Close by, white-hot gas would fill the frame and hide its strands: show it as gold.
        uniform(p,"artHeat",s.artHeat*(1-.12f*nearness(s)*(1-s.film)));
        gl_uniform_2f(gl_get_uniform_location(p,"artRange"),ArtDisk::first(s),ArtDisk::span(s));
        // Sharper as the camera looks down on the disk or nears it; none at the opening view.
        float above=ease(7,20,std::abs(90-s.inclination)),far_=1-nearness(s);
        uniform(p,"artSharp",s.artistic?s.artSharpness*(1-(1-above)*far_*(1-s.artBaseSharpness*(1-.5f*s.film))):0.f);uniform(p,"artFiberStrength",s.artFibers/1.4f);uniform(p,"film",s.artistic?s.film:0.f);uniform(p,"artStrandContrast",1+.7f*nearness(s)*(1-.6f*s.film));
        if(s.artistic) texture(artDisk.get(),0);
        bool fine=!s.artistic && s.gasDetail>0 && s.fluid && s.volume && !s.physical && s.flowView==0;
        uniform(p,"ignition",s.ignition);
        uniform(p,"gasNoise",s.artistic?4:0);uniform(p,"gasDetail",fine?s.gasDetail:0.f);
        if(fine) texture(gasNoise.get(),0);
        if(s.artistic) texture(fiberNoise.get(),4);
        bool useSky=s.milkyWay && s.background==0 && diagnostic==0 && sky.ready();
        uniform(p,"milkyWayTexture",5);uniform(p,"milkyWayEnabled",useSky?1:0);
        if(useSky) { gl_active_texture(0x84C5); texture(sky.get(),5); }
        uniform(p,"skyBrightness",s.skyBrightness);uniform(p,"skyRotation",s.skyRotation*pi/180);
        uniform(p,"skyWidth",sky.width());uniform(p,"skySoftness",s.artistic?s.skySoftness:1.f);
        bool detailed=useSky && skyDetail.ready() && s.skyDetail>0;
        uniform(p,"skyDetailTexture",10);uniform(p,"skyDetail",detailed?s.skyDetail:0.f);uniform(p,"skyDetailWidth",std::max(1.f,skyDetail.width()));
        if(detailed) {texture(skyDetail.get(),10);gl_active_texture(0x84C0);}
        uniform(p,"skyContrast",s.skyContrast);uniform(p,"skySaturation",s.skySaturation);
        uniform(p,"skyBlackPoint",s.skyBlackPoint);uniform(p,"skyWarmth",s.skyWarmth);
        uniform(p,"starsEnabled",s.stars?1:0);uniform(p,"starBrightness",s.starBrightness);
        uniform(p,"starDensity",s.starDensity);uniform(p,"starSize",s.starSize);
        uniform(p,"starColor",s.starColor);uniform(p,"starFollow",s.starFollow);
        bool catalog=useSky && s.stars && s.starCatalog && stars.ready();
        uniform(p,"starCatalog",catalog?1:0);uniform(p,"starGrid",stars.grid());
        uniform(p,"starMagnitudeLimit",s.starMagnitudeLimit);
        uniform(p,"starCells",6);uniform(p,"starData",7);uniform(p,"starColors",8);
        if(catalog) stars.bind();
        uniform(p,"cinematicGrade",s.cinematicGrade?1:0);
        uniform(p,"spaceBlend",s.spaceBlend);
        uniform(p,"particlesEnabled",s.particles && !s.artistic?1:0);uniform(p,"particleStrength",s.particleStrength);
        uniform(p,"particleBrightness",s.particleBrightness);uniform(p,"particleSize",s.particleSize);
        uniform(p,"particleSizeVariety",s.particleSizeVariety);uniform(p,"particleLifetime",s.particleLifetime);
        uniform(p,"particleWhiteness",s.particleWhiteness);
        uniform(p,"volumeModel",s.volume && (!s.fluid || s.artistic || flowReady(time))?1:0);uniform(p,"diskThickness",s.thickness);
        uniform(p,"diskOpacity",s.opacity);uniform(p,"flowRadialCells",static_cast<float>(gridUsed));
        if(s.artistic) {
            uniform(p,"fluidEnabled",1);uniform(p,"fluidView",0);uniform(p,"flowInner",s.artInner*.93f);uniform(p,"flowOuter",s.outer);
            uniform(p,"flowRadialCells",256.f);
        } else if(flow && s.fluid) flow->bind(p,s.flowView,time);
    }
    // CAst: halve the bright scene into glow[0..last], then sum it back into glow[0].
    // Level weights are a bell curve over size relative to the frame, so the glow
    // looks the same at any resolution. Returns the coarsest level used.
    int drawGlow(int w,int h,bool withStreak) {
        int last=0;float weights[glowLevels]{},total=0;
        for(int i=0;i<glowLevels;++i) {
            int lw=w>>(i+1),lh=h>>(i+1);
            if(i>0 && std::min(lw,lh)<4) break;
            glow[i].resize(std::max(1,lw),std::max(1,lh));last=i;
            float octave=std::log2(1080.f/glow[i].height);
            weights[i]=std::exp(-.5f*std::pow((octave-3.9f)/1.7f,2.f));total+=weights[i];
        }
        gl_use_program(glowDown);uniform(glowDown,"source",0);
        for(int i=0;i<=last;++i) {
            Target const& src=i==0?scene:glow[i-1];
            glow[i].bind();texture(src.texture,0);uniform(glowDown,"extractBright",i==0?1:0);
            gl_uniform_2f(gl_get_uniform_location(glowDown,"texel"),1.f/src.width,1.f/src.height);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        if(withStreak) {
            int from=0;while(from<last && glow[from].height>150) ++from;
            streakA.resize(glow[from].width,glow[from].height);streakB.resize(glow[from].width,glow[from].height);
            gl_use_program(streak);uniform(streak,"source",0);
            float aspect=static_cast<float>(h)/w;
            Target* out[]={&streakA,&streakB,&streakA,&streakB};GLuint in[]={glow[from].texture,streakA.texture,streakB.texture,streakA.texture};
            float const strides[]={.007f,.007f,.026f,.09f}; // Fractions of the frame height.
            for(int pass=0;pass<4;++pass) {
                out[pass]->bind();texture(in[pass],0);uniform(streak,"extractBright",pass==0?1:0);
                
                gl_uniform_2f(gl_get_uniform_location(streak,"stride"),pass==0?0:strides[pass]*aspect,pass==0?strides[0]:0);glDrawArrays(GL_TRIANGLES,0,3);
            }
        }
        // glow[i] = weight[i]*glow[i] + sum of coarser levels, coarsest first.
        gl_use_program(glowUp);uniform(glowUp,"source",0);
        glEnable(GL_BLEND);
        using BlendColor=void(APIENTRY*)(GLfloat,GLfloat,GLfloat,GLfloat);
        static auto blendColor=reinterpret_cast<BlendColor>(glfwGetProcAddress("glBlendColor"));
        if(!blendColor) throw std::runtime_error("Blend color unavailable.");
        for(int i=last;i>0;--i) {
            float keep=weights[i-1]/total;
            blendColor(keep,keep,keep,keep);glBlendFunc(GL_ONE,0x8001); // GL_CONSTANT_COLOR
            glow[i-1].bind();texture(glow[i].texture,0);
            uniform(glowUp,"weight",i==last?weights[last]/total:1.f);
            gl_uniform_2f(gl_get_uniform_location(glowUp,"texel"),1.f/glow[i].width,1.f/glow[i].height);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        glDisable(GL_BLEND);
        return last;
    }
    void draw(Settings const& s,double time,int width,int height,int x=0,int diagnostic=0,GLuint output=0,bool exact=false) {
        int w=std::max(1,static_cast<int>(width*s.scale)),h=std::max(1,static_cast<int>(height*s.scale));
        gl_active_texture(0x84C0); scene.resize(w,h);
        glDisable(GL_DEPTH_TEST); glDisable(GL_BLEND); glDisable(GL_SCISSOR_TEST); gl_bind_vertex_array(vao);
        if(s.artistic && s.disk) artDisk.draw(s,time,fiberNoise,gasNoise);
        bool reusePaths=PathRenderer::handles(s,diagnostic) && double(w)*h<pathsFailedAt;
        if(!s.fastPaths) {paths.reset();pathsFailedAt=1e18;} // Switching it back on tries again.
        if(reusePaths) try {
            if(!paths) {pathsFailedAt=0;paths=std::make_unique<PathRenderer>();pathsFailedAt=1e18;}
            paths->draw(s,w,h,exact,scene,{sky.width(),float(stars.count()),skyDetail.width(),s.skyDetail},[&](GLuint p,Settings const& settings) {setTraceUniforms(p,settings,time,w,h,0);});
            if(s.pathFail || glGetError()!=GL_NO_ERROR) throw std::runtime_error("Fast renderer: OpenGL error.");
            scene.bind();
        } catch(std::exception const& e) {
            // Draw this frame, and any as large, the slower way.
            pathsError=e.what();paths.reset();reusePaths=false;
            if(pathsFailedAt>0) pathsFailedAt=double(w)*h;
            while(glGetError()!=GL_NO_ERROR) {}
            glColorMask(1,1,1,1);glDisable(GL_BLEND);
        }
        if(!reusePaths) {
            scene.bind(); gl_use_program(ray);
            setTraceUniforms(ray,s,time,w,h,diagnostic);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        fastActive=reusePaths?1.f:0.f;fastMemory=paths?paths->bytes()/1048576.f:0.f;
        if(diagnostic==0 && s.ringPass && !reusePaths) {
            gl_use_program(ring);setTraceUniforms(ring,s,time,w,h,diagnostic);
            // CAst: 3 pixels either side, up to 8 samples, costs about 3 ms at 1600x900.
            constexpr int ringSamples=8;
            uniform(ring,"ringSamples",static_cast<float>(ringSamples));
            constexpr int tile=16;int tilesX=(w+tile-1)/tile,tilesY=(h+tile-1)/tile;
            static auto uniform2i=reinterpret_cast<void(APIENTRY*)(GLint,GLint,GLint)>(glfwGetProcAddress("glUniform2i"));
            static auto drawInstanced=reinterpret_cast<void(APIENTRY*)(GLenum,GLint,GLsizei,GLsizei)>(glfwGetProcAddress("glDrawArraysInstanced"));
            if(!uniform2i || !drawInstanced) throw std::runtime_error("Instanced drawing unavailable.");
            uniform2i(gl_get_uniform_location(ring,"tiles"),tilesX,tilesY);uniform(ring,"tileSize",static_cast<float>(tile));
            // The first sample replaces the pixel; the rest add to it.
            uniform(ring,"firstSample",0);drawInstanced(GL_TRIANGLES,0,6*tilesX*tilesY,1);
            glEnable(GL_BLEND);glBlendFunc(GL_ONE,GL_ONE);
            uniform(ring,"firstSample",1);drawInstanced(GL_TRIANGLES,0,6*tilesX*tilesY,ringSamples-1);
            glDisable(GL_BLEND);
        }
        int last=drawGlow(w,h,s.streak>0);
        gl_bind_framebuffer(GL_FRAMEBUFFER,output); glViewport(x,0,width,height); gl_use_program(post);
        texture(scene.texture,0); texture(glow[0].texture,1); texture(s.streak>0?streakB.texture:glow[last].texture,2);
        uniform(post,"scene",0); uniform(post,"bloomTexture",1); uniform(post,"exposure",s.artistic?s.exposure*(1+1.1f*s.film)*(1-.15f*nearness(s)*(1-s.film)):s.exposure); uniform(post,"bloom",s.bloom);
        uniform(post,"streakTexture",2); uniform(post,"streak",s.streak);uniform(post,"haze",s.haze);float film=s.artistic?s.film:0.f;int wide=0;while(wide<last && glow[wide].height>s.wideFrom) ++wide;
        texture(glow[wide].texture,3);uniform(post,"wideTexture",3);
        int fog=last;while(fog>0 && glow[fog].height<12) --fog;
        texture(glow[fog].texture,4);uniform(post,"fogTexture",4);uniform(post,"film",film);uniform(post,"gold",film*s.filmGold*(1-ease(9,22,s.distance)));uniform(post,"goldLight",s.goldLight);uniform(post,"lensGlow",s.lensGlow);uniform(post,"lensHaze",s.lensHaze);uniform(post,"lensFog",s.lensFog*ease(10,26,s.distance));
        uniform(post,"grain",s.grain);uniform(post,"grainSeed",float(std::fmod(time*7.31,1.)));uniform(post,"warmGlow",s.artistic?s.warmGlow:0.f);uniform(post,"vignette",s.artistic?s.vignette:0.f);
        uniform(post,"diagnostic",diagnostic); glDrawArrays(GL_TRIANGLES,0,3);
    }
};
std::vector<unsigned char> readPixels(int x,int width,int height,bool offscreen=false) {
    std::vector<unsigned char> pixels(static_cast<size_t>(width)*height*3);
    glPixelStorei(GL_PACK_ALIGNMENT,1); glReadBuffer(offscreen?GL_COLOR_ATTACHMENT0:GL_BACK); glReadPixels(x,0,width,height,GL_RGB,GL_UNSIGNED_BYTE,pixels.data());
    size_t stride=static_cast<size_t>(width)*3;
    for(int y=0;y<height/2;++y) for(size_t i=0;i<stride;++i)
        std::swap(pixels[static_cast<size_t>(y)*stride+i],pixels[static_cast<size_t>(height-1-y)*stride+i]);
    return pixels;
}
void metadata(std::string const& path,Settings const& s,double time,std::string const& backend) {
    std::ofstream out(path+".txt");
    if(!out) throw std::runtime_error("Could not save render metadata.");
    double a=s.metric==1?static_cast<double>(s.spin):0;
    out<<(s.metric==1?"Kerr":"Schwarzschild")<<" black hole; units GM/c^2 and GM/c^3; spin="<<a<<"\n"
        <<(s.artistic?"Painted disk":s.fluid && s.volume?"Reconstructed gas layer with grey absorption":"Thin opaque prograde disk")
        <<", inner="<<(s.artistic?double(s.artInner):blackhole::kerrIsco(a))<<", outer="<<s.outer<<"\nObserver: static above 6 rg; smooth transition to ZAMO below 3 rg in Kerr. No travel-velocity aberration.\n"
        <<"Mode="<<(s.artistic?"Artistic":s.physical?"Physical shifts + illustrative emission":"Cinematic")<<"\n"
        <<"Mass_solar="<<s.mass*1e6<<" Time_rg="<<time<<" Physical_seconds_per_playback_second="<<s.speed<<"\n"
        <<"Distance_rg="<<s.distance<<" Inclination_deg="<<s.inclination<<" Yaw_deg="<<s.yaw<<" Vertical_FOV_deg="<<s.fov<<"\n"
        <<"Pan_deg="<<s.pan<<" Tilt_deg="<<s.tilt<<" Roll_deg="<<s.roll<<" CameraSmoothing_seconds="<<s.cameraSmoothing<<"\n"
        <<"Temperature_K="<<s.temperature<<" Exposure="<<s.exposure<<" Bloom="<<s.bloom<<" LensStreak="<<s.streak<<"\n"
        <<"Quality="<<s.quality<<" Samples="<<s.samples<<" Scale="<<s.scale<<" Background="<<s.background<<" Disk="<<s.disk<<" Delays="<<s.delays<<" FastRenderer="<<s.fastPaths<<"\n";
    if(s.artistic) out<<"Version=artistic: the disk is painted artwork, not simulated; the bending of light is calculated. InnerEdge_rg="<<s.artInner
        <<" Fibers="<<s.artFibers<<" Wisps="<<s.artWisps<<" Heat="<<s.artHeat<<" Haze="<<s.haze<<" Thickness_H_over_r="<<s.thickness<<" Opacity="<<s.opacity
        <<"\nLook after the disk described in James, von Tunzelmann, Franklin & Thorne 2015, arXiv:1502.03808.\n";
    else out<<"DiskModel="<<(s.fluid?"effective-potential fluid":"procedural reference")<<" Grid="<<s.flowGrid<<"x"<<s.flowGrid*2
        <<" Backend="<<backend<<" BackendRequested="<<s.flowBackend<<" Alpha="<<s.viscosity<<" Stirring="<<s.stirring<<" FlowView="<<s.flowView<<" History=512tg at 4tg spacing; seed=7\n";
    out<<"MilkyWay="<<(s.milkyWay && s.background==0)<<" SkyBrightness="<<s.skyBrightness<<" SkyRotation_deg="<<s.skyRotation
        <<" SkyContrast="<<s.skyContrast<<" SkySaturation="<<s.skySaturation<<" SkyBlackLevel="<<s.skyBlackPoint<<" SkyWarmth="<<s.skyWarmth<<" SkyDetail="<<s.skyDetail
        <<" StarOverlay="<<s.stars<<" StarBrightness="<<s.starBrightness<<" StarDensity="<<s.starDensity<<" StarSize="<<s.starSize
        <<" StarColor="<<s.starColor<<" StarFollowMilkyWay="<<s.starFollow
        <<" StarCatalog="<<(s.starCatalog && !starCatalogNote.empty())<<" StarMagnitudeLimit="<<s.starMagnitudeLimit<<"\n"
        <<" SpaceBlend="<<s.spaceBlend<<" CinematicDoppler="<<(s.physical || s.artistic?0.f:s.doppler)<<" CinematicGrade="<<s.cinematicGrade<<" FineParticles="<<s.particles<<" ParticleAmount="<<s.particleStrength
        <<" ParticleBrightness="<<s.particleBrightness<<" ParticleSize="<<s.particleSize<<" ParticleSizeVariety="<<s.particleSizeVariety
        <<" ParticleLifetime="<<s.particleLifetime<<" ParticleWhiteness="<<s.particleWhiteness<<"\n";
    if(!s.artistic) out<<"Decorative disk effects apply only to cinematic emission. Particles are orbiting emissivity details, not simulated matter.\n";
    if(s.milkyWay && s.background==0 && s.stars) out<<(s.starCatalog && !starCatalogNote.empty()
        ?"Stars: "+starCatalogNote+"; drawn as lensed points with brightness compressed for display (x1.585 per magnitude instead of x2.512).\n"
        :std::string("Stars: decorative random overlay, not a catalog.\n"));
    if(s.milkyWay && s.background==0) out<<skyCredit<<" | "<<skyCreditDetail<<"\n"
        <<"Earth's sky in the galactic orientation of the lab's original panorama, not the sky around this black hole.\n"
        <<"Sky adapted by rotation, brightness, filtering, tone mapping and gravitational lensing.\n";
    if(!s.artistic) out<<"Volume="<<(s.fluid && s.volume)<<" Thickness_H_over_r="<<s.thickness<<" Grey_opacity="<<s.opacity
        <<" DetailContrast="<<s.detailContrast<<" FineStreaks="<<(s.physical?0.f:s.gasDetail)<<" OuterFade="<<s.outerFade<<" HeightTaper=sqrt-envelope ParticleModel=flaring-glints HistoryInterpolation=velocity-reconstructed\nVertical structure is reconstructed from 2D gas; not evolved in 3D.\n";
}
// Sky credit badge, rendered by CAst's UI at the requested size and alpha
// blended into exported frames where the lab drew its ImGui credit.
struct Credit {
    std::vector<unsigned char> rgba; int width=0,height=0;
    void composite(std::vector<unsigned char>& rgb,int frameWidth,int frameHeight) const {
        if(rgba.empty()) return;
        int left=frameWidth-width-7,top=frameHeight-height-7;
        for(int y=0;y<height;++y) {
            int fy=top+y; if(fy<0 || fy>=frameHeight) continue;
            for(int x=0;x<width;++x) {
                int fx=left+x; if(fx<0 || fx>=frameWidth) continue;
                unsigned char const* src=&rgba[(static_cast<size_t>(y)*width+x)*4];
                unsigned char* dst=&rgb[(static_cast<size_t>(fy)*frameWidth+fx)*3];
                int alpha=src[3];
                for(int c=0;c<3;++c) dst[c]=static_cast<unsigned char>((src[c]*alpha+dst[c]*(255-alpha)+127)/255);
            }
        }
    }
};
// MovieControls from the lab without its ImGui panel.
struct MovieControls {
    blackhole_view::CameraPath path;
    blackhole_view::CameraPose customStart;
    blackhole_view::CameraPose captureCamera;
    int resolution=1,rate=1,format=0;
    float duration=10,previewPosition=0;
    bool freeze=false,preview=false,previewPlay=false,request=false;
    std::string destination;
    std::string status;
    std::filesystem::path defaultDirectory="exports";
    std::unique_ptr<blackhole_view::MovieWriter> writer;
    Target output;
    Settings scene;
    blackhole_view::CameraPath shot;
    double startTime=0,started=0;
    int width=1920,height=1080,fps=30,total=300,submitted=0;
    bool png=false,hold=false,hasFrame=false;
    std::string file,backend,renderError;
    Credit credit;
    bool active() const {return bool(writer);}
    void manifest(std::string const& state,int count) {
        auto name=png?(std::filesystem::path(file)/"movie").string():file;
        metadata(name,scene,startTime,backend);
        std::ofstream out(name+".txt",std::ios::app);
        out<<"ExportStatus="<<state<<" Frames="<<count<<" PlannedFrames="<<total<<" FPS="<<fps<<" Width="<<width<<" Height="<<height
           <<" Duration_seconds="<<double(count)/fps<<"\nCameraPath="<<blackhole_view::shotIds[static_cast<int>(shot.shot)]
           <<" Sweep="<<shot.sweep<<" Travel="<<shot.travel<<" Ease="<<shot.ease<<" FreezeDisk="<<hold
           <<" Altitude="<<shot.altitude<<" Impact="<<shot.impact<<" Bank="<<shot.bank<<" Framing="<<shot.framing<<" Arc="<<shot.arc<<" PassLeft="<<shot.left
           <<"\nEndDistance="<<shot.end.distance<<" EndInclination="<<shot.end.inclination<<" EndYaw="<<shot.end.yaw<<" EndFov="<<shot.end.fov
           <<" EndPan="<<shot.end.pan<<" EndTilt="<<shot.end.tilt<<" EndRoll="<<shot.end.roll
           <<"\nCamera progress = frame / (planned frames - 1); gas time = "<<(hold?"start (frozen).":"start + frame / fps * playback rate.")<<"\n";
        if(!out) throw std::runtime_error("Could not save movie metadata.");
    }
    void start(Settings const& current,double time,std::string const& name,bool sequence,int w,int h,int frameRate,int frames,
               blackhole_view::CameraPath const& pathValue,bool frozen,bool useCustomStart=true) {
        if(active()) return;
        scene=current;scene.scale=1;scene.orbit=false;
        shot=pathValue;if(useCustomStart && shot.shot==blackhole_view::Shot::custom)applyCamera(scene,customStart);
        startTime=time;file=name;png=sequence;width=w;height=h;fps=frameRate;total=frames;hold=frozen;
        submitted=0;hasFrame=false;started=glfwGetTime();backend="pending";renderError.clear();
        writer=std::make_unique<blackhole_view::MovieWriter>(file,png,width,height,fps);
        status="Preparing export...";preview=false;previewPlay=false;
    }
    void startFromUi(Settings const& s,double time) {
        static constexpr int widths[]={1280,1920,2560,3840},heights[]={720,1080,1440,2160},rates[]={24,30,60};
        std::string name=destination;
        if(destination.empty()) {
            auto stamp=std::chrono::system_clock::now().time_since_epoch().count();
            name=(defaultDirectory/("blackhole-"+std::to_string(stamp)+(format==0?".mp4":""))).string();
        }
        if(format==0 && std::filesystem::path(name).extension()!=".mp4")name+=".mp4";
        Settings startScene=s;
        if(path.shot==blackhole_view::Shot::still)applyCamera(startScene,captureCamera);
        try {start(startScene,time,name,format==1,widths[resolution],heights[resolution],rates[rate],int(std::lround(duration*rates[rate])),path,freeze);}
        catch(std::exception const& e) {status=e.what();}
    }
    void tick(Renderer& renderer) {
        try {
        if(!writer)return;
        if(writer->done) {
            std::string error=renderError.empty()?writer->error():renderError;int count=writer->written;
            bool cancel=writer->cancelled;
            backend=scene.artistic?"painted":renderer.flow&&scene.fluid?renderer.flow->backendName():"procedural";
            try {manifest(error.empty()?(cancel?"cancelled":"complete"):"failed",count);}
            catch(std::exception const& e) {if(error.empty())error=e.what();}
            status=error.empty()?(cancel?"Stopped: ":"Saved: ")+file+" ("+std::to_string(count)+" frames)":"Export failed: "+error;
            writer.reset();return;
        }
        if(writer->cancelled || submitted>=total || !writer->available())return;
        double time=startTime+(hold?0.:double(submitted)/fps*scene.speed/blackhole::gravitationalSeconds(scene.mass*1e6));
        renderer.prepareFlow(scene,time,false);
        if(usesFlow(scene) && !renderer.flowReady(time)) {status="Preparing gas for frame "+std::to_string(submitted+1);return;}
        Settings frame=scene;applyCamera(frame,blackhole_view::cameraAt(cameraPose(scene),shot,total>1?double(submitted)/(total-1):0,cameraMinimum(scene)));
        gl_active_texture(0x84C0);output.resize(width,height);
        renderer.draw(frame,time,width,height,0,0,output.fbo,true);
        auto pixels=readPixels(0,width,height,true);
        if(scene.milkyWay && scene.background==0) credit.composite(pixels,width,height);
        if(writer->submit(pixels)) {++submitted;hasFrame=true;}
        if(submitted==total)writer->finish();
        status="Rendering / encoding";
        } catch(std::exception const& e) {
            renderError=e.what();status="Export failed: "+renderError;
            if(writer)writer->cancel();
        }
    }
};
// Viewport overlays drawn where the lab drew ImGui windows: 0 = sky credit
// (bottom right), 1 = "Preparing disk" box (centered).
constexpr char overlayVertex[]=R"GLSL(#version 330 core
uniform vec4 rect;
out vec2 uv;
void main() {
    vec2 p=vec2(gl_VertexID&1,(gl_VertexID>>1)&1);
    uv=vec2(p.x,1.0-p.y); gl_Position=vec4(mix(rect.xy,rect.zw,p),0,1);
}
)GLSL";
constexpr char overlayFragment[]=R"GLSL(#version 330 core
in vec2 uv;
out vec4 color;
uniform sampler2D image;
uniform float opacity;
void main() { color=texture(image,uv); color.a*=opacity; }
)GLSL";
struct Overlay {
    GLuint texture=0; int width=0,height=0;
    ~Overlay() {if(texture) glDeleteTextures(1,&texture);}
};
// CAst: the opening flight. The sky fades in from black while the gas is prepared,
// the disk then ignites from the inside out as the camera sweeps down into the scene's
// own view, and it drifts slowly around the hole until the user takes the camera.
struct Entrance {
    static constexpr double fadeSeconds=2.8,leastWait=2,flightSeconds=11,burnSeconds=8,driftSpeed=.6; // Degrees per second.
    bool camera=false,light=false; // Still steering; still fading in or igniting.
    bool hold=false; // Wait in the dark, for instance while the stars are loaded.
    double clock=0,flight=-1,burn=-1,drift=0,speed=0,progress=0,startProgress=0,startSpeed=0;
    blackhole_view::CameraPose from,to,velocity; // velocity: per second, for a smooth handover.

    void start(blackhole_view::CameraPose target) {
        if(camera) target=to;
        *this=Entrance{};camera=light=true;from=to=target;
        from.distance=std::min(200.f,target.distance*4);
        // For the opening shot this puts the Milky Way right behind the hole.
        from.inclination=target.inclination<=90?std::max(4.f,target.inclination-11):std::min(176.f,target.inclination+11);
        from.yaw=target.yaw-62;from.roll=0;
        if(std::abs(target.pan)<40) from.pan=0;
        if(std::abs(target.tilt)<40) from.tilt=0;
    }
    void stop() {camera=light=hold=false;}
    blackhole_view::CameraPose pose() const {
        auto p=to;
        if(progress<1) {
            float t=static_cast<float>(std::max(0.,progress));
            float low=t*t*(3-2*t);
            auto mix=[](float a,float b,float k){return a+(b-a)*k;};
            p.distance=from.distance*std::pow(to.distance/from.distance,t);
            p.inclination=mix(from.inclination,to.inclination,low);
            // Rise over the disk while it lights, then drop back toward it.
            float above=std::min(p.inclination,180-p.inclination),rise=std::min(17.f,.4f*above)*std::pow(std::sin(pi*t),2.f);
            p.inclination+=p.inclination<=90?-rise:rise;
            p.yaw=mix(from.yaw,to.yaw,t);p.roll=from.roll+std::remainder(to.roll-from.roll,360.f)*low;
            p.pan=from.pan+std::remainder(to.pan-from.pan,360.f)*low;p.tilt=mix(from.tilt,to.tilt,low);
        }
        p.yaw=std::remainder(p.yaw+static_cast<float>(drift),360.f);
        return p;
    }
    // ready: there is gas to light, or nothing to wait for.
    void step(double dt,bool ready,bool play) {
        if(hold) return;
        clock+=dt;
        if(burn<0 && ready && clock>=leastWait) burn=0;
        else if(burn>=0) burn+=dt;
        if(clock>=fadeSeconds && burn>=burnSeconds) light=false;
        if(!camera) return;
        auto before=pose();
        if(progress<1) {
            if(burn<0) {
                // Creep closer, ever slower, for as long as the gas takes.
                speed+=(.04*(1-progress/.3)-speed)*std::min(1.,dt/1.2);progress+=speed*dt;
            } else {
                if(flight<0) {flight=0;startProgress=progress;startSpeed=speed;}
                flight+=dt;
                double t=std::min(1.,flight/flightSeconds),t3=t*t*t,rest=1-t3*(10-15*t+6*t*t);
                progress=t>=1?1:1-rest*(1-startProgress)+startSpeed*flightSeconds*(t-t3*(6-8*t+3*t*t));
            }
        }
        double late=std::clamp((flight/flightSeconds-.55)/.45,0.,1.);
        if(progress<1 || play) drift+=dt*driftSpeed*late*late*(3-2*late);
        drift=std::remainder(drift,360.);
        if(dt>0) {
            auto now=pose();float k=static_cast<float>(1/dt);
            velocity={(now.distance-before.distance)*k,(now.inclination-before.inclination)*k,std::remainder(now.yaw-before.yaw,360.f)*k,
                (now.fov-before.fov)*k,std::remainder(now.pan-before.pan,360.f)*k,(now.tilt-before.tilt)*k,std::remainder(now.roll-before.roll,360.f)*k};
        }
    }
    // The scene as lit now.
    void apply(Settings& s) const {
        if(!light) return;
        double t=std::clamp((clock-.1)/fadeSeconds,0.,1.);t=t*t*(3-2*t);
        s.exposure*=static_cast<float>(t*t);
        if(s.artistic) {
            // Until the disk outshines them, the Milky Way and its stars can be seen.
            float dark=static_cast<float>(1-std::clamp((burn-1)/3.5,0.,1.));
            s.skyBrightness=std::max(s.skyBrightness,.085f*dark);s.starBrightness=std::max(s.starBrightness,.55f*dark);
        }
        if(burn>=burnSeconds) return;
        // Far enough for the last lensed images of the outer edge to have settled.
        double k=std::max(0.,burn)/burnSeconds,reach=2.1*s.outer+50;
        s.ignition=static_cast<float>(std::max(1e-3,reach*k*(.45+.55*k)));
    }
    float opacity() const {double t=light?std::clamp((clock-1)/fadeSeconds,0.,1.):1;return static_cast<float>(t);}
};
struct Session {
    Renderer renderer;
    Settings s,otherVersion=openingScene(true); // CAst: each version keeps its own scene and clock.
    double otherTime=0;
    MovieControls movie;
    Entrance entrance;
    blackhole_view::CameraPose smoothedCamera;
    Settings displayed;
    double time=0,statusUntil=0;
    std::string status,flowStatus;
    bool buffering=false,preparing=false,exporting=false;
    Credit viewCredit;
    Overlay overlays[2];
    GLuint overlayProgram=0;
    Session() {
        movie.customStart=cameraPose(s);
        smoothedCamera=cameraPose(s);movie.captureCamera=smoothedCamera;displayed=s;
    }
    // Switches between the Scientific and Artistic versions; how it is drawn and played stays.
    void showVersion(bool artistic) {
        if(s.artistic==artistic || movie.active()) return;
        entrance.stop();movie.preview=false;
        std::swap(s,otherVersion);std::swap(time,otherTime);
        auto const& from=otherVersion;
        s.scale=from.scale;s.quality=from.quality;s.samples=from.samples;s.fastPaths=from.fastPaths;s.pathMemory=from.pathMemory;
        s.cameraSmoothing=from.cameraSmoothing;s.moveSpeed=from.moveSpeed;s.play=from.play;s.uiScale=from.uiScale;
        smoothedCamera=cameraPose(s);
    }
    // Leaves the camera where the entrance has it, gliding to a stop.
    void takeCamera() {
        if(!entrance.camera) return;
        entrance.camera=entrance.hold=false;
        auto p=entrance.pose();auto const& v=entrance.velocity;float k=s.cameraSmoothing;
        p.distance=std::clamp(p.distance+v.distance*k,cameraMinimum(s),200.f);p.inclination=std::clamp(p.inclination+v.inclination*k,1.f,179.f);
        p.yaw=std::remainder(p.yaw+v.yaw*k,360.f);p.pan=std::remainder(p.pan+v.pan*k,360.f);p.tilt+=v.tilt*k;p.roll=std::remainder(p.roll+v.roll*k,360.f);
        applyCamera(s,p);
    }
    ~Session() {if(overlayProgram) gl_delete_program(overlayProgram);}
    std::string backend() const {return s.artistic?"painted":renderer.flow&&s.fluid?renderer.flow->backendName():"procedural";}
    void drawOverlay(int slot,int w,int h,float opacity=1) {
        Overlay const& overlay=overlays[slot];
        if(!overlay.texture || overlay.width<1 || overlay.height<1) return;
        if(!overlayProgram) {
            GLuint v=shader(GL_VERTEX_SHADER,overlayVertex),f=shader(GL_FRAGMENT_SHADER,overlayFragment),p=gl_create_program();
            gl_attach_shader(p,v);gl_attach_shader(p,f);gl_link_program(p);gl_delete_shader(v);gl_delete_shader(f);
            GLint ok=0;gl_get_program_iv(p,GL_LINK_STATUS,&ok);
            if(!ok) {gl_delete_program(p);throw std::runtime_error("Overlay shader failed to link.");}
            overlayProgram=p;
        }
        int left=slot==0?std::max(8,w-overlay.width-7):(w-overlay.width)/2;
        int bottom=slot==0?7:(h-overlay.height)/2;
        auto ndcX=[&](int x){return 2.f*x/w-1;};auto ndcY=[&](int y){return 2.f*y/h-1;};
        glViewport(0,0,w,h);gl_bind_vertex_array(renderer.vao);gl_use_program(overlayProgram);
        gl_uniform_1i(gl_get_uniform_location(overlayProgram,"image"),0);
        gl_uniform_1f(gl_get_uniform_location(overlayProgram,"opacity"),opacity);
        GLint rect=gl_get_uniform_location(overlayProgram,"rect");
        using Uniform4f=void(APIENTRY*)(GLint,GLfloat,GLfloat,GLfloat,GLfloat);
        static auto uniform4f=reinterpret_cast<Uniform4f>(glfwGetProcAddress("glUniform4f"));
        if(uniform4f) uniform4f(rect,ndcX(left),ndcY(bottom),ndcX(left+overlay.width),ndcY(bottom+overlay.height));
        texture(overlay.texture,0);
        glEnable(GL_BLEND);glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);glColorMask(1,1,1,0);
        glDrawArrays(GL_TRIANGLE_STRIP,0,4);
        glColorMask(1,1,1,1);glDisable(GL_BLEND);
    }
};
thread_local std::string lastError;
int copyText(std::string const& text,char* buffer,int size) {
    if(buffer && size>0) {
        size_t count=std::min(text.size(),static_cast<size_t>(size-1));
        std::memcpy(buffer,text.data(),count);buffer[count]=0;
    }
    return static_cast<int>(text.size());
}
struct Value {
    void* pointer=nullptr; int type=0; // 0 float, 1 int, 2 bool, 3 Shot
};
Value cameraField(blackhole_view::CameraPose& p,std::string const& key) {
    if(key=="distance") return {&p.distance,0};
    if(key=="inclination") return {&p.inclination,0};
    if(key=="yaw") return {&p.yaw,0};
    if(key=="fov") return {&p.fov,0};
    if(key=="pan") return {&p.pan,0};
    if(key=="tilt") return {&p.tilt,0};
    if(key=="roll") return {&p.roll,0};
    return {};
}
Value field(Session& session,std::string const& name) {
    auto& s=session.s;
#define CAST_FLOAT(n) if(name==#n) return {&s.n,0};
#define CAST_INT(n) if(name==#n) return {&s.n,1};
#define CAST_BOOL(n) if(name==#n) return {&s.n,2};
    CAST_FLOAT(distance) CAST_FLOAT(inclination) CAST_FLOAT(yaw) CAST_FLOAT(fov) CAST_FLOAT(outer)
    CAST_FLOAT(pan) CAST_FLOAT(tilt) CAST_FLOAT(roll) CAST_FLOAT(cameraSmoothing) CAST_FLOAT(moveSpeed)
    CAST_FLOAT(mass) CAST_FLOAT(speed) CAST_FLOAT(temperature) CAST_FLOAT(exposure) CAST_FLOAT(bloom) CAST_FLOAT(streak)
    CAST_FLOAT(scale) CAST_FLOAT(orbitSpeed) CAST_FLOAT(uiScale) CAST_FLOAT(spin) CAST_INT(metric)
    CAST_INT(quality) CAST_INT(samples) CAST_INT(background) CAST_BOOL(fluid) CAST_BOOL(volume)
    CAST_FLOAT(thickness) CAST_FLOAT(opacity) CAST_INT(flowGrid) CAST_INT(flowView) CAST_INT(flowBackend)
    CAST_BOOL(artistic) CAST_FLOAT(artInner) CAST_FLOAT(artFibers) CAST_FLOAT(artWisps) CAST_FLOAT(artHeat) CAST_FLOAT(artSharpness) CAST_FLOAT(artBaseSharpness) CAST_FLOAT(warmGlow) CAST_FLOAT(film) CAST_FLOAT(lensGlow) CAST_FLOAT(lensHaze) CAST_FLOAT(lensFog) CAST_FLOAT(wideFrom) CAST_FLOAT(grain) CAST_FLOAT(artThinning) CAST_FLOAT(artSolid) CAST_FLOAT(artTail) CAST_FLOAT(filmGold) CAST_FLOAT(artFall) CAST_FLOAT(goldLight) CAST_FLOAT(vignette) CAST_FLOAT(skySoftness) CAST_FLOAT(haze)
    CAST_FLOAT(viscosity) CAST_FLOAT(stirring) CAST_FLOAT(detailContrast) CAST_FLOAT(doppler) CAST_FLOAT(gasDetail) CAST_FLOAT(outerFade)
    CAST_BOOL(milkyWay) CAST_BOOL(cinematicGrade) CAST_BOOL(particles)
    CAST_FLOAT(skyBrightness) CAST_FLOAT(skyRotation) CAST_FLOAT(particleStrength) CAST_FLOAT(spaceBlend)
    CAST_FLOAT(particleBrightness) CAST_FLOAT(particleSize) CAST_FLOAT(particleSizeVariety)
    CAST_FLOAT(particleLifetime) CAST_FLOAT(particleWhiteness)
    CAST_FLOAT(skyContrast) CAST_FLOAT(skySaturation) CAST_FLOAT(skyBlackPoint) CAST_FLOAT(skyWarmth) CAST_FLOAT(skyDetail)
    CAST_BOOL(stars) CAST_FLOAT(starBrightness) CAST_FLOAT(starDensity) CAST_FLOAT(starSize)
    CAST_FLOAT(starColor) CAST_FLOAT(starFollow)
    CAST_BOOL(starCatalog) CAST_FLOAT(starMagnitudeLimit)
    CAST_BOOL(physical) CAST_BOOL(disk) CAST_BOOL(delays) CAST_BOOL(play) CAST_BOOL(orbit)
    CAST_BOOL(fastPaths) CAST_BOOL(ringPass) CAST_BOOL(pathRefine) CAST_BOOL(pathFail) CAST_INT(pathSteps) CAST_INT(pathSpacing)
    CAST_FLOAT(pathMemory) CAST_FLOAT(pathTolerance) CAST_FLOAT(pathQuickStep) CAST_FLOAT(pathStepSpan)
#undef CAST_FLOAT
#undef CAST_INT
#undef CAST_BOOL
    if(name=="fastActive") return {&session.renderer.fastActive,0};
    if(name=="entrance") return {&session.entrance.camera,2};
    if(name=="entranceHold") return {&session.entrance.hold,2};
    if(name=="entranceLight") return {&session.entrance.light,2};
    if(name=="fastMemory") return {&session.renderer.fastMemory,0};
    auto& m=session.movie;auto& p=m.path;
    if(name=="movie.shot") return {&p.shot,3};
    if(name=="movie.sweep") return {&p.sweep,0};
    if(name=="movie.travel") return {&p.travel,0};
    if(name=="movie.altitude") return {&p.altitude,0};
    if(name=="movie.impact") return {&p.impact,0};
    if(name=="movie.bank") return {&p.bank,0};
    if(name=="movie.framing") return {&p.framing,0};
    if(name=="movie.arc") return {&p.arc,0};
    if(name=="movie.left") return {&p.left,2};
    if(name=="movie.ease") return {&p.ease,2};
    if(name=="movie.resolution") return {&m.resolution,1};
    if(name=="movie.rate") return {&m.rate,1};
    if(name=="movie.format") return {&m.format,1};
    if(name=="movie.duration") return {&m.duration,0};
    if(name=="movie.previewPosition") return {&m.previewPosition,0};
    if(name=="movie.freeze") return {&m.freeze,2};
    if(name=="movie.preview") return {&m.preview,2};
    if(name=="movie.previewPlay") return {&m.previewPlay,2};
    if(name.rfind("movie.end.",0)==0) return cameraField(p.end,name.substr(10));
    if(name.rfind("movie.start.",0)==0) return cameraField(m.customStart,name.substr(12));
    if(name.rfind("movie.capture.",0)==0) return cameraField(m.captureCamera,name.substr(14));
    return {};
}
template<class Function> int guarded(Function&& function) {
    try {return function();}
    catch(std::exception const& e) {lastError=e.what();return 0;}
    catch(...) {lastError="Unknown black hole engine error.";return 0;}
}
}

struct BhInput {
    float mouseDx,mouseDy,wheel;
    int dragLeft,dragRight,dragMiddle;
    int keyW,keyA,keyS,keyD,keyQ,keyE,shift;
    int pressSpace,pressR;
    int mouse,keyboard;
};
struct BhState {
    int preparing,exporting,buffering,movieActive;
    int written,total,submitted,flowReady;
    double time,exportElapsed;
};

CAST_API int bh_last_error(char* buffer,int size) {return copyText(lastError,buffer,size);}

CAST_API void* bh_create() {
    try {
        load_gl([](char const* name)->void* {return reinterpret_cast<void*>(glfwGetProcAddress(name));});
        return new Session();
    } catch(std::exception const& e) {lastError=e.what();return nullptr;}
}

CAST_API void bh_destroy(void* handle) {
    auto* session=static_cast<Session*>(handle);
    if(!session) return;
    try {
        auto& movie=session->movie;
        if(movie.active()) {
            movie.writer->cancel();
            while(!movie.writer->done)std::this_thread::sleep_for(std::chrono::milliseconds(5));
            movie.tick(session->renderer);
        }
    } catch(...) {}
    delete session;
}

CAST_API int bh_set_sky(void* handle,unsigned char const* rgb,int width,int height) {
    return guarded([&] {static_cast<Session*>(handle)->renderer.sky.set(rgb,width,height);return 1;});
}

// Requires the GL context. 0 without an error: too large for this GPU.
CAST_API int bh_set_sky_detail(void* handle,unsigned char const* values,int width,int height) {
    lastError.clear();
    return guarded([&] {return static_cast<Session*>(handle)->renderer.skyDetail.set(values,width,height)?1:0;});
}

// Requires the GL context. count<=0 removes the catalog.
CAST_API int bh_set_star_catalog(void* handle,float const* cells,int grid,float const* stars,unsigned char const* colors,int count,char const* note) {
    return guarded([&] {
        static_cast<Session*>(handle)->renderer.stars.set(cells,grid,stars,colors,count);
        starCatalogNote=count>0 && note?note:"";
        return 1;
    });
}

CAST_API void bh_set_ffmpeg(char const* path) {ffmpeg_executable_override=path?path:"";}

CAST_API void bh_set_export_directory(void* handle,char const* path) {
    static_cast<Session*>(handle)->movie.defaultDirectory=path?std::filesystem::path(path):std::filesystem::path("exports");
}

// which: 0 = viewport PNG, 1 = movie frames.
CAST_API void bh_set_credit(void* handle,int which,unsigned char const* rgba,int width,int height) {
    auto* session=static_cast<Session*>(handle);
    Credit& credit=which==1?session->movie.credit:session->viewCredit;
    credit.width=width;credit.height=height;
    if(rgba && width>0 && height>0) credit.rgba.assign(rgba,rgba+static_cast<size_t>(width)*height*4);
    else credit.rgba.clear();
}

// Requires the session's GL context to be current. Null pixels hide the overlay.
CAST_API void bh_set_overlay(void* handle,int slot,unsigned char const* rgba,int width,int height) {
    auto* session=static_cast<Session*>(handle);
    if(slot<0 || slot>1) return;
    Overlay& overlay=session->overlays[slot];
    if(!rgba || width<1 || height<1) {overlay.width=overlay.height=0;return;}
    if(!overlay.texture) glGenTextures(1,&overlay.texture);
    gl_active_texture(0x84C0);glBindTexture(GL_TEXTURE_2D,overlay.texture);
    glPixelStorei(GL_UNPACK_ALIGNMENT,1);
    glTexImage2D(GL_TEXTURE_2D,0,0x8058,width,height,0,GL_RGBA,GL_UNSIGNED_BYTE,rgba); // RGBA8
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,0x812F);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,0x812F);
    overlay.width=width;overlay.height=height;
}

CAST_API int bh_get(void* handle,char const* name,double* out) {
    auto value=field(*static_cast<Session*>(handle),name);
    if(!value.pointer || !out) return 0;
    switch(value.type) {
    case 0: *out=*static_cast<float*>(value.pointer);break;
    case 1: *out=*static_cast<int*>(value.pointer);break;
    case 2: *out=*static_cast<bool*>(value.pointer)?1:0;break;
    default: *out=static_cast<int>(*static_cast<blackhole_view::Shot*>(value.pointer));break;
    }
    return 1;
}

CAST_API int bh_set(void* handle,char const* name,double input) {
    auto& session=*static_cast<Session*>(handle);
    if(std::string_view(name)=="entrance") {
        if(input==0) session.takeCamera();
        else if(!session.movie.active()) {
            session.movie.preview=false;session.entrance.start(cameraPose(session.s));
            applyCamera(session.s,session.entrance.pose());session.smoothedCamera=session.entrance.pose();
        }
        return 1;
    }
    if(std::string_view(name)=="artistic") {session.showVersion(input!=0);return 1;}
    for(char const* taking:{"distance","inclination","yaw","fov","pan","tilt","roll","orbit","movie.preview"})
        if(!std::strcmp(name,taking)) session.takeCamera();
    auto value=field(*static_cast<Session*>(handle),name);
    if(!value.pointer || !std::isfinite(input)) return 0;
    switch(value.type) {
    case 0: *static_cast<float*>(value.pointer)=static_cast<float>(input);break;
    case 1: *static_cast<int*>(value.pointer)=static_cast<int>(std::lround(input));break;
    case 2: *static_cast<bool*>(value.pointer)=input!=0;break;
    default: *static_cast<blackhole_view::Shot*>(value.pointer)=static_cast<blackhole_view::Shot>(std::clamp(static_cast<int>(std::lround(input)),0,7));break;
    }
    return 1;
}

CAST_API void bh_reset_scene(void* handle) {
    auto* session=static_cast<Session*>(handle);
    session->entrance.stop();resetScene(session->s,session->time);
}

CAST_API void bh_movie_set_a(void* handle) {auto* s=static_cast<Session*>(handle);s->movie.customStart=s->movie.captureCamera;}
CAST_API void bh_movie_set_b(void* handle) {auto* s=static_cast<Session*>(handle);s->movie.path.end=s->movie.captureCamera;}
CAST_API void bh_movie_request(void* handle) {static_cast<Session*>(handle)->movie.request=true;}
CAST_API void bh_movie_stop(void* handle) {auto* s=static_cast<Session*>(handle);if(s->movie.writer)s->movie.writer->cancel();}
CAST_API void bh_movie_set_destination(void* handle,char const* path) {static_cast<Session*>(handle)->movie.destination=path?path:"";}
CAST_API int bh_movie_status(void* handle,char* buffer,int size) {return copyText(static_cast<Session*>(handle)->movie.status,buffer,size);}

CAST_API int bh_status(void* handle,char* buffer,int size) {
    auto* s=static_cast<Session*>(handle);
    return copyText(s->status.empty()?s->flowStatus:s->status,buffer,size);
}
CAST_API int bh_flow_status(void* handle,char* buffer,int size) {return copyText(static_cast<Session*>(handle)->flowStatus,buffer,size);}

CAST_API void bh_state(void* handle,BhState* out) {
    auto* s=static_cast<Session*>(handle);
    auto& movie=s->movie;
    out->preparing=s->preparing;out->exporting=s->exporting;out->buffering=s->buffering;out->movieActive=movie.active();
    out->written=movie.writer?int(movie.writer->written):0;out->total=movie.total;out->submitted=movie.submitted;
    out->flowReady=s->s.artistic || s->renderer.flowReady(s->time);
    out->time=s->time;out->exportElapsed=movie.active()?glfwGetTime()-movie.started:0;
}

CAST_API double bh_kerr_horizon(double spin) {return blackhole::kerrHorizon(spin);}
CAST_API double bh_kerr_isco(double spin) {return blackhole::kerrIsco(spin);}
CAST_API double bh_gravitational_seconds(double solarMasses) {return blackhole::gravitationalSeconds(solarMasses);}
CAST_API double bh_camera_minimum(void* handle) {return cameraMinimum(static_cast<Session*>(handle)->s);}
CAST_API double bh_camera_horizon(void* handle) {return cameraHorizon(static_cast<Session*>(handle)->s);}

// One iteration of the lab's interactive loop, rendering into framebuffer `fbo`.
CAST_API int bh_frame(void* handle,BhInput const* input,double elapsed,int w,int h,unsigned fbo) {
    auto* session=static_cast<Session*>(handle);
    return guarded([&] {
        auto& s=session->s;auto& movie=session->movie;auto& renderer=session->renderer;auto& time=session->time;
        BhInput const in=*input;
        double dt=std::clamp(elapsed,0.,.1);
        if(glfwGetTime()>session->statusUntil) session->status.clear();
        if(!movie.active()) {
            bool flying=in.keyboard && (in.keyW || in.keyA || in.keyS || in.keyD || in.keyQ || in.keyE);
            if(flying || (in.mouse && (in.dragLeft || in.dragRight || in.dragMiddle || in.wheel!=0))) session->takeCamera();
            if(in.keyboard) {
                if(in.pressSpace) s.play=!s.play;
                if(in.pressR) {session->entrance.stop();resetScene(s,time);}
                if(!movie.preview) {
                    double right=double(in.keyD!=0)-double(in.keyA!=0);
                    double forward=double(in.keyW!=0)-double(in.keyS!=0);
                    double up=double(in.keyE!=0)-double(in.keyQ!=0);
                    double length=std::sqrt(right*right+forward*forward+up*up);
                    if(length>0) {
                        double gap=std::max(.02f,s.distance-cameraHorizon(s));
                        double step=std::min(dt*s.moveSpeed*(in.shift?3:1)*std::min(1.,gap/5.),gap*.2)/length;
                        applyCamera(s,blackhole_view::moveCamera(cameraPose(s),right*step,up*step,forward*step,cameraMinimum(s)));s.orbit=false;
                    }
                }
            }
            if(in.mouse && !movie.preview) {
                if(in.dragLeft) {
                    s.orbit=false;
                    s.yaw+=in.mouseDx*.25f;
                    s.inclination=std::clamp(s.inclination+in.mouseDy*.25f,1.f,179.f);
                }
                if(in.dragRight) {
                    s.pan=std::remainder(s.pan+in.mouseDx*.18f,360.f);
                    s.tilt=std::clamp(s.tilt-in.mouseDy*.18f,-85.f,85.f);
                }
                if(in.dragMiddle) {
                    double step=std::min(s.distance,3*std::max(.02f,s.distance-cameraHorizon(s)))*.0015;
                    applyCamera(s,blackhole_view::moveCamera(cameraPose(s),-in.mouseDx*step,in.mouseDy*step,0,cameraMinimum(s)));s.orbit=false;
                }
                s.distance=std::clamp(cameraHorizon(s)+(s.distance-cameraHorizon(s))*std::exp(-in.wheel*.08f),cameraMinimum(s),200.f);
            }
        }
        s.yaw=std::remainder(s.yaw,360.f);
        s.distance=std::max(s.distance,cameraMinimum(s));
        if(movie.request) {session->takeCamera();session->entrance.stop();movie.request=false;movie.startFromUi(s,time);}
        bool exporting=movie.active();
        if(exporting)movie.tick(renderer);
        else renderer.prepareFlow(s,time,false);
        bool buffering=false;
        if(!exporting && s.play && !(movie.preview && movie.freeze)) {
            double step=dt*s.speed/blackhole::gravitationalSeconds(s.mass*1e6);
            if(usesFlow(s)) {
                buffering=!renderer.flow->advance(time,step);
                buffering=buffering || step>blackhole_view::historySpacing;
            } else time+=step;
            if(s.orbit && !movie.preview && !session->entrance.camera) s.yaw=std::remainder(s.yaw+static_cast<float>(dt)*s.orbitSpeed,360.f);
        }
        auto& flowStatus=session->flowStatus;
        flowStatus.clear();
        if(usesFlow(s) && renderer.flow) {
            if(!renderer.flowReady(time)) flowStatus="Preparing fluid history... "+std::to_string(static_cast<int>(std::clamp((renderer.flow->newest()+512)/(time+516)*100,0.,100.)))+"%";
            else flowStatus=buffering?"Buffering fluid / playback limited":"Fluid ready";
            flowStatus+=" | "+renderer.flow->backendName();
        }
        session->buffering=buffering;session->exporting=exporting;
        session->preparing=!exporting && usesFlow(s) && !renderer.flowReady(time);
        glDisable(0x8DB9); // GL_FRAMEBUFFER_SRGB: the post pass writes display values.
        gl_bind_framebuffer(GL_FRAMEBUFFER,fbo); glViewport(0,0,w,h); glClearColor(.035f,.043f,.058f,1); glClear(GL_COLOR_BUFFER_BIT);
        Settings displayed=s;
        if(exporting) {
            if(movie.hasFrame) {
                using Blit=void(APIENTRY*)(GLint,GLint,GLint,GLint,GLint,GLint,GLint,GLint,GLbitfield,GLenum);
                static auto blit=reinterpret_cast<Blit>(glfwGetProcAddress("glBlitFramebuffer"));
                float fit=std::min(float(w)/movie.width,float(h)/movie.height);
                int fw=int(movie.width*fit),fh=int(movie.height*fit),x=(w-fw)/2,y=(h-fh)/2;
                if(blit) {
                    gl_bind_framebuffer(0x8CA8,movie.output.fbo);gl_bind_framebuffer(0x8CA9,fbo);
                    blit(0,0,movie.width,movie.height,x,y,x+fw,y+fh,GL_COLOR_BUFFER_BIT,GL_LINEAR);
                    gl_bind_framebuffer(GL_FRAMEBUFFER,fbo);
                }
            }
        } else {
            auto& entrance=session->entrance;
            if(entrance.camera || entrance.light) {
                entrance.step(dt,!usesFlow(s) || renderer.flowReady(time),s.play);
                if(entrance.camera) {
                    applyCamera(s,entrance.pose());session->smoothedCamera=entrance.pose();
                    if(entrance.progress>=1 && s.orbit) entrance.camera=false; // The user's own orbit goes on.
                }
                entrance.apply(displayed);
                // The original renderer would draw a black disk until there is gas.
                if(entrance.light && entrance.burn<0 && (!PathRenderer::handles(displayed,0) || renderer.pathsFailedAt<1e17)) displayed.disk=false;
            }
            session->smoothedCamera=blackhole_view::smoothCamera(session->smoothedCamera,cameraPose(s),dt,s.cameraSmoothing);
            session->smoothedCamera.distance=std::max(session->smoothedCamera.distance,cameraMinimum(s));
            applyCamera(displayed,session->smoothedCamera);
            if(movie.preview) {
                if(movie.previewPlay) {
                    movie.previewPosition=std::min(1.f,movie.previewPosition+static_cast<float>(dt)/movie.duration);
                    if(movie.previewPosition>=1)movie.previewPlay=false;
                }
                auto base=movie.path.shot==blackhole_view::Shot::custom?movie.customStart:cameraPose(s);
                applyCamera(displayed,blackhole_view::cameraAt(base,movie.path,movie.previewPosition,cameraMinimum(s)));
            }
            movie.captureCamera=cameraPose(displayed);
            renderer.draw(displayed,time,w,h,0,0,fbo);
            session->displayed=displayed;
        }
        gl_bind_framebuffer(GL_FRAMEBUFFER,fbo);
        if(!exporting && s.milkyWay && s.background==0) session->drawOverlay(0,w,h,session->entrance.opacity());
        // The entrance covers a normal wait; say so if it takes much longer.
        if(session->preparing && (!session->entrance.light || session->entrance.clock>8)) session->drawOverlay(1,w,h);
        return 1;
    });
}

// "Save PNG...": the current viewport scene at viewport size, plus its sidecar.
CAST_API int bh_save_png(void* handle,char const* path,int w,int h) {
    auto* session=static_cast<Session*>(handle);
    int ok=guarded([&] {
        auto& renderer=session->renderer;auto const& displayed=session->displayed;
        Target target;
        gl_active_texture(0x84C0);target.resize(w,h);
        renderer.draw(displayed,session->time,w,h,0,0,target.fbo,true);
        auto pixels=readPixels(0,w,h,true);
        if(displayed.milkyWay && displayed.background==0) session->viewCredit.composite(pixels,w,h);
        std::string error;
        if(!write_png_rgb(path,w,h,pixels.data(),error)) throw std::runtime_error(error);
        metadata(path,displayed,session->time,session->backend());
        session->status=std::string("Saved ")+path;
        return 1;
    });
    if(!ok) session->status=lastError;
    session->statusUntil=glfwGetTime()+5;
    return ok;
}
