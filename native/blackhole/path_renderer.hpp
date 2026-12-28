// CAst: owns the passes in path_shaders.hpp. Included by cast_blackhole.cpp inside its
// anonymous namespace, after Settings and Target.
class PathRenderer {
    static constexpr int tile=16,atlasTiles=128,listWidth=1024,ringSamples=8,kinds=blackhole_view::pathSegments+1;
    static void nearest() {
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
    }
    // Light paths with room for a fixed number of stretches each.
    struct Paths {
        static constexpr int limit=1+2*blackhole_view::pathSegments;
        GLuint fbo=0,textures[limit]{};int width=0,height=0,stretches=-1;bool wide=false;
        Paths()=default;Paths(Paths const&)=delete;Paths& operator=(Paths const&)=delete;
        ~Paths() {clear();}
        void clear() {
            if(fbo) {gl_delete_framebuffers(1,&fbo);glDeleteTextures(limit,textures);}
            fbo=0;width=height=0;stretches=-1;
        }
        size_t texelBytes() const {return stretches<0?0:(wide?16:8)+24*size_t(stretches);}
        size_t bytes() const {return texelBytes()*width*height;}
        // rayWithCount: also keep the number of stretches beside the sky direction.
        void resize(int w,int h,int count,bool rayWithCount) {
            if(w==width && h==height && count==stretches && rayWithCount==wide) return;
            clear();gl_gen_framebuffers(1,&fbo);glGenTextures(limit,textures);
            gl_active_texture(0x84C0);gl_bind_framebuffer(GL_FRAMEBUFFER,fbo);
            GLenum buffers[limit];int used=1+2*count;
            for(int i=0;i<used;++i) {
                glBindTexture(GL_TEXTURE_2D,textures[i]);
                if(i==0 && rayWithCount) glTexImage2D(GL_TEXTURE_2D,0,0x8814,w,h,0,GL_RGBA,GL_FLOAT,nullptr); // RGBA32F
                else if(i==0) glTexImage2D(GL_TEXTURE_2D,0,0x8230,w,h,0,0x8227,GL_FLOAT,nullptr); // RG32F
                else if(i%2) glTexImage2D(GL_TEXTURE_2D,0,0x8D70,w,h,0,0x8D99,GL_UNSIGNED_INT,nullptr); // RGBA32UI
                else glTexImage2D(GL_TEXTURE_2D,0,0x823C,w,h,0,0x8228,GL_UNSIGNED_INT,nullptr); // RG32UI
                nearest();
                buffers[i]=GL_COLOR_ATTACHMENT0+i;
                gl_framebuffer_texture_2d(GL_FRAMEBUFFER,buffers[i],GL_TEXTURE_2D,textures[i],0);
            }
            gl_draw_buffers(used,buffers);
            bool complete=gl_check_framebuffer_status(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE;
            width=w;height=h;stretches=count;wide=rayWithCount;
            if(!complete || glGetError()==GL_OUT_OF_MEMORY) {clear();throw std::runtime_error("Light path storage unavailable.");}
        }
        void bind() const {gl_bind_framebuffer(GL_FRAMEBUFFER,fbo);glViewport(0,0,width,height);}
        void read(GLuint p,char const* const* names,int slot) const {
            for(int i=0;i<1+2*stretches;++i) {uniform(p,names[i],slot+i);texture(textures[i],slot+i);}
        }
    };
    // An atlas of tiles, and the sky its paths reach.
    struct Atlas {
        Paths paths;Target sky;
        size_t bytes() const {return paths.bytes()+size_t(sky.width)*sky.height*8;}
        // Rows of blocks, kept while they fit so that a drifting camera does not reallocate.
        void fit(int blocks,int stretches,bool spare) {
            int rows=(blocks+atlasTiles-1)/atlasTiles,have=paths.height/tile;
            if(paths.stretches==stretches && rows<=have && (rows==have || (spare && rows*4/3+8>=have))) return;
            if(spare) rows=std::max(rows,std::min(rows+rows/8,limitRows()));
            paths.resize(atlasTiles*tile,rows*tile,stretches,false);
            gl_active_texture(0x84C0);sky.resize(atlasTiles*tile,rows*tile);
        }
        void clear() {paths.clear();gl_active_texture(0x84C0);sky.resize(1,1);}
    };
    static int limitRows() {static GLint size=0;if(!size)glGetIntegerv(GL_MAX_TEXTURE_SIZE,&size);return size/tile;}

    static constexpr char const* pathNames[]{"rays","pathA0","pathB0","pathA1","pathB1","pathA2","pathB2"};
    static constexpr char const* coarseNames[]{"coarseRays","coarseA0","coarseB0","coarseA1","coarseB1","coarseA2","coarseB2"};
    GLuint coarse_=program(blackhole_view::coarseFragment.c_str()),count_=program(blackhole_view::tileFragment.c_str()),
        ringTiles_=program(blackhole_view::ringTileFragment.c_str()),tilePath_=program(blackhole_view::tilePathFragment.c_str()),
        ringPath_=program(blackhole_view::ringPathFragment.c_str()),sky_=program(blackhole_view::pathSkyFragment.c_str()),
        shade_=program(blackhole_view::tileShadeFragment.c_str(),blackhole_view::tileVertex.c_str()),
        ringShade_=program(blackhole_view::ringShadeFragment.c_str()),
        resolve_=program(blackhole_view::ringResolveFragment.c_str(),blackhole_view::tileVertex.c_str());
    Paths coarsePaths_;
    Atlas atlas_[kinds],ring_;
    Target tileMask_,ringLight_;
    GLuint tileList_=0;
    int first_[kinds]{},tiles_[kinds]{},capacity_[kinds]{},ringFirst_=0,ringCount_=0,ringCapacity_=0;
    bool stored_=false,traced_=false; // All tiles fit at once; every pixel was traced.
    bool moving_=false;
    size_t budget_=0;
    std::vector<float> pathKey_,skyKey_;

    // Memory the paths may take: the setting, but never more than a third of what is free.
    size_t memoryLimit(float megabytes) const {
        size_t free=freeVideoMemory();
        size_t limit=size_t(std::max(16.f,megabytes)*1048576);
        if(free>0) limit=std::min(limit,std::max<size_t>(64ull<<20,(free+bytes())/3));
        return limit;
    }
    static void ringUniforms(GLuint p) {uniform(p,"ringSamples",static_cast<float>(ringSamples));}
    void listUniforms(GLuint p,int first) const {uniform(p,"tileList",1);uniform(p,"firstTile",first);texture(tileList_,1);}
    static void pathUniforms(GLuint p,Settings const& s) {
        uniform(p,"slab",(s.artistic?3.4f:6.4f)*s.thickness);uniform(p,"pathRadius",1.2f*s.outer);uniform(p,"pathDelay",2*(s.distance+s.outer)+200);
    }
    // Sorts the tiles by how many stretches they need, and finds those on the ring.
    // Reads one small image back, only when paths change.
    template<class SetUniforms> void listTiles(Settings const& level,int w,int h,int spacing,SetUniforms&& uniforms) {
        int across=(w+tile-1)/tile,up=(h+tile-1)/tile;
        gl_active_texture(0x84C0);tileMask_.resize(across,up);tileMask_.bind();
        gl_use_program(count_);uniform(count_,"coarseRays",9);uniform(count_,"coarseSpacing",spacing);texture(coarsePaths_.textures[0],9);
        glColorMask(1,0,0,0);glDrawArrays(GL_TRIANGLES,0,3);
        gl_use_program(ringTiles_);uniforms(ringTiles_,level);ringUniforms(ringTiles_);
        glColorMask(0,1,0,0);glDrawArrays(GL_TRIANGLES,0,3);glColorMask(1,1,1,1);
        std::vector<float> mask(static_cast<size_t>(across)*up*4),lists[kinds+1];
        glReadBuffer(GL_COLOR_ATTACHMENT0);glPixelStorei(GL_PACK_ALIGNMENT,1);glReadPixels(0,0,across,up,GL_RGBA,GL_FLOAT,mask.data());
        for(int y=0;y<up;++y) for(int x=0;x<across;++x) {
            float const* texel=&mask[(static_cast<size_t>(y)*across+x)*4];
            auto add=[&](std::vector<float>& list) {list.push_back(float(x));list.push_back(float(y));};
            add(lists[std::clamp(int(texel[0]+.5f),0,kinds-1)]);
            if(texel[1]>.5f) add(lists[kinds]);
        }
        // One list; each kind is padded to whole atlas rows so a pass over an atlas
        // row never reads tiles of the next kind.
        std::vector<float> all;
        for(int k=0;k<=kinds;++k) {
            int count=int(lists[k].size()/2),first=int(all.size()/2);
            if(k<kinds) {first_[k]=first;tiles_[k]=count;} else {ringFirst_=first;ringCount_=count;}
            all.insert(all.end(),lists[k].begin(),lists[k].end());
            all.resize((all.size()/2+atlasTiles-1)/atlasTiles*atlasTiles*2,-1.f);
        }
        int rows=int((all.size()/2+listWidth-1)/listWidth)+1;all.resize(static_cast<size_t>(rows)*listWidth*2,-1.f);
        if(!tileList_) glGenTextures(1,&tileList_);
        gl_active_texture(0x84C1);glBindTexture(GL_TEXTURE_2D,tileList_);glPixelStorei(GL_UNPACK_ALIGNMENT,1);
        glTexImage2D(GL_TEXTURE_2D,0,0x8230,listWidth,rows,0,0x8227,GL_FLOAT,all.data());nearest(); // RG32F, RG
    }
    // Sizes the atlases: everything at once if the limit allows. Otherwise each holds a
    // batch, drawn over and over, and paths are interpolated anew every frame.
    void plan() {
        auto cost=[](int k) {return size_t(tile*tile)*(16+24*k);};
        size_t const ringCost=size_t(ringSamples)*tile*tile*(16+72+8);
        auto rowsFor=[](size_t blocks) {return (blocks+atlasTiles-1)/atlasTiles;};
        size_t need=rowsFor(size_t(ringCount_)*ringSamples)*atlasTiles/ringSamples*ringCost;int used=ringCount_?1:0;
        bool fits=rowsFor(size_t(ringCount_)*ringSamples)<=size_t(limitRows());
        for(int k=0;k<kinds;++k) if(tiles_[k]) {need+=rowsFor(tiles_[k])*atlasTiles*cost(k);++used;fits=fits && rowsFor(tiles_[k])<=size_t(limitRows());}
        size_t left=budget_>coarsePaths_.bytes()?budget_-coarsePaths_.bytes():0;
        stored_=fits && need+need/8<=left;
        size_t share=left/std::max(used,1);
        for(int k=0;k<kinds;++k) {
            int rows=std::clamp(int(share/cost(k))/atlasTiles,1,limitRows());
            capacity_[k]=stored_?tiles_[k]:std::min(tiles_[k],rows*atlasTiles);
            // Released before the others grow.
            if(!tiles_[k]) atlas_[k].clear();
        }
        ringCapacity_=stored_?ringCount_:std::min(ringCount_,std::clamp(int(share/ringCost),atlasTiles/ringSamples,limitRows()*atlasTiles/ringSamples));
        if(!ringCount_) {ring_.clear();gl_active_texture(0x84C0);ringLight_.resize(1,1);}
        for(int k=0;k<kinds;++k) if(tiles_[k]) atlas_[k].fit(capacity_[k],k,stored_);
        if(!ringCount_) return;
        ring_.fit(ringCapacity_*ringSamples,kinds-1,stored_);
        gl_active_texture(0x84C0);ringLight_.resize(ring_.paths.width,ring_.paths.height);
    }
    // Only the atlas rows in use.
    static void rows(int blocks) {glViewport(0,0,atlasTiles*tile,(blocks+atlasTiles-1)/atlasTiles*tile);}
    template<class SetUniforms> void drawSky(Atlas const& atlas,int first,int blocks,Settings const& s,bool stars,SetUniforms&& uniforms) {
        atlas.sky.bind();rows(blocks);gl_use_program(sky_);uniforms(sky_,s);uniform(sky_,"cameraYaw",s.yaw*pi/180);uniform(sky_,"drawStars",stars?1:0);
        listUniforms(sky_,first);uniform(sky_,"rays",9);texture(atlas.paths.textures[0],9);
        glDrawArrays(GL_TRIANGLES,0,3);
    }
    template<class SetUniforms> void useShade(GLuint p,Atlas const& atlas,Settings const& s,SetUniforms&& uniforms) {
        gl_use_program(p);uniforms(p,s);pathUniforms(p,s);
        uniform(p,"cameraYaw",s.yaw*pi/180);uniform(p,"gasSteps",s.pathSteps);uniform(p,"stepSpan",moving_?2*s.pathStepSpan:s.pathStepSpan);uniform(p,"storedStretches",atlas.paths.stretches);
        uniform(p,"particlesEnabled",0);uniform(p,"glintsEnabled",s.particles && !s.physical && s.particleStrength>0 && s.particleBrightness>0?1:0);
        // Unused samplers still need a unit of their own type.
        for(int i=0;i<Paths::limit;++i) uniform(p,pathNames[i],9+i);
        atlas.paths.read(p,pathNames,9);
        uniform(p,"skyCache",5);texture(atlas.sky.texture,5);
    }
public:
    PathRenderer()=default;
    PathRenderer(PathRenderer const&)=delete;PathRenderer& operator=(PathRenderer const&)=delete;
    ~PathRenderer() {
        for(GLuint p:{coarse_,count_,ringTiles_,tilePath_,ringPath_,sky_,shade_,ringShade_,resolve_}) gl_delete_program(p);
        if(tileList_) glDeleteTextures(1,&tileList_);
    }
    // The volumetric emission view of a thin gas layer; everything else stays with
    // the per-frame ray marcher.
    static bool handles(Settings const& s,int diagnostic) {
        return s.fastPaths && diagnostic==0 && s.fluid && s.disk && s.volume && s.flowView==0 && s.samples==1 && s.thickness<=.03f && s.opacity>0;
    }
    size_t bytes() const {
        size_t sum=coarsePaths_.bytes()+ring_.bytes()+size_t(ringLight_.width)*ringLight_.height*8;
        for(auto const& atlas:atlas_) sum+=atlas.bytes();
        return sum;
    }
    // exact: trace every pixel even if the camera is moving, for saved pictures.
    template<class SetUniforms> void draw(Settings const& s,int w,int h,bool exact,Target const& scene,std::vector<float> const& skyState,SetUniforms&& uniforms) {
        glDisable(GL_BLEND);
        Settings level=s;level.yaw=0;level.metric=1;if(s.metric!=1)level.spin=0;
        // Longer steps while the camera moves differ by about 0.01 of 255 levels.
        float const fullStep=s.quality==0?.04f:s.quality==1?.02f:.01f,quickStep=std::max(fullStep,s.pathQuickStep);
        int const spacing=std::clamp(s.pathSpacing,1,4);
        std::vector<float> key{float(w),float(h),float(spacing),s.pathMemory,s.pathQuickStep,s.distance,s.inclination,s.fov,s.pan,s.tilt,s.roll,level.spin,s.thickness,s.outer,s.outerFade,float(s.quality),float(s.artistic),s.artistic?s.artInner:0.f};
        bool changed=key!=pathKey_;
        if(changed) {
            pathKey_.clear();skyKey_.clear();traced_=false;
            budget_=memoryLimit(s.pathMemory);
            coarsePaths_.resize((w+spacing-1)/spacing+3,(h+spacing-1)/spacing+3,kinds-1,true);
            coarsePaths_.bind();gl_use_program(coarse_);uniforms(coarse_,level);pathUniforms(coarse_,s);uniform(coarse_,"coarseStep",float(spacing));uniform(coarse_,"stepSize",s.artistic?fullStep:quickStep);
            // The thin painted layer: longer steps would miss corners of it that count later.
            glDrawArrays(GL_TRIANGLES,0,3);
            listTiles(level,w,h,spacing,uniforms);plan();
        }
        // A resting camera gets every pixel traced, once.
        bool trace=exact || (!changed && stored_ && s.pathRefine);
        bool newPaths=changed || (trace && !traced_);
        moving_=changed && !exact;
        std::vector<float> skyKey{s.yaw,float(s.background),float(s.milkyWay),s.skyBrightness,s.skyRotation,s.skyContrast,s.skySaturation,s.skyBlackPoint,
            s.skyWarmth,float(s.stars),s.starBrightness,s.starDensity,s.starSize,s.starColor,s.starFollow,float(s.starCatalog),s.starMagnitudeLimit};
        skyKey.insert(skyKey.end(),skyState.begin(),skyState.end());
        bool newSky=newPaths || skyKey!=skyKey_;
        for(int k=0;k<kinds;++k) for(int from=0;from<tiles_[k];from+=capacity_[k]) {
            int count=std::min(capacity_[k],tiles_[k]-from),first=first_[k]+from;
            Atlas const& atlas=atlas_[k];
            if(newPaths || !stored_) {
                atlas.paths.bind();rows(count);gl_use_program(tilePath_);uniforms(tilePath_,level);pathUniforms(tilePath_,s);ringUniforms(tilePath_);
                listUniforms(tilePath_,first);uniform(tilePath_,"coarseSpacing",trace?0:spacing);uniform(tilePath_,"skipRing",s.ringPass && ringCount_?1:0);
                uniform(tilePath_,"tolerance",s.pathTolerance);uniform(tilePath_,"stepSize",trace?fullStep:quickStep);
                coarsePaths_.read(tilePath_,coarseNames,9);
                glDrawArrays(GL_TRIANGLES,0,3);
            }
            if(newSky || !stored_) drawSky(atlas,first,count,s,true,uniforms);
            useShade(shade_,atlas,s,uniforms);listUniforms(shade_,first);
            scene.bind();glDrawArrays(GL_TRIANGLES,0,6*count);
        }
        if(s.ringPass) for(int from=0;from<ringCount_;from+=ringCapacity_) {
            int count=std::min(ringCapacity_,ringCount_-from),first=ringFirst_+from,blocks=count*ringSamples;
            if(newPaths || !stored_) {
                ring_.paths.bind();rows(blocks);gl_use_program(ringPath_);uniforms(ringPath_,level);pathUniforms(ringPath_,s);
                ringUniforms(ringPath_);listUniforms(ringPath_,first);uniform(ringPath_,"stepSize",trace?fullStep:quickStep);
                glDrawArrays(GL_TRIANGLES,0,3);
            }
            if(newSky || !stored_) drawSky(ring_,first,blocks,s,false,uniforms);
            // ringPixel must agree in every pass, so all of them see the level camera.
            useShade(ringShade_,ring_,level,uniforms);uniform(ringShade_,"cameraYaw",s.yaw*pi/180);
            ringUniforms(ringShade_);listUniforms(ringShade_,first);
            ringLight_.bind();rows(blocks);glDrawArrays(GL_TRIANGLES,0,3);
            scene.bind();gl_use_program(resolve_);uniforms(resolve_,level);ringUniforms(resolve_);listUniforms(resolve_,first);
            uniform(resolve_,"atlas",0);texture(ringLight_.texture,0);
            glDrawArrays(GL_TRIANGLES,0,6*count);
        }
        pathKey_=key;skyKey_=skyKey;traced_=trace;
    }
};
