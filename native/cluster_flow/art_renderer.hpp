#pragma once
// CAst: draws the Artistic version of Cluster Flow, see art_shaders.hpp. Included by
// cast_cluster_flow.cpp inside its anonymous namespace, after the lab's program().
struct ArtSettings {
    float exposure=1,glow=1;
    float depth=.32f; // Of the dark matter: half the slab on show, 1 for all of it.
    float streamLight=1,streamSpan=9; // Billions of years behind the time on show.
};
struct ArtView {
    Vector eye,forward,right,up,focus;
    float slice=1,slicePosition=0;
    int samples=192;
};

class ArtRenderer {
    static constexpr GLenum rgba16f=0x881A,texture0=0x84C0;
    static constexpr int levels=9;
    struct Target {
        GLuint fbo=0,texture=0;int width=0,height=0;
        Target()=default;Target(Target const&)=delete;Target& operator=(Target const&)=delete;
        ~Target() {if(fbo) gl_delete_framebuffers(1,&fbo);if(texture) glDeleteTextures(1,&texture);}
        void resize(int w,int h) {
            w=std::max(1,w);h=std::max(1,h);
            if(w==width && h==height) return;
            if(!fbo) {gl_gen_framebuffers(1,&fbo);glGenTextures(1,&texture);}
            glBindTexture(GL_TEXTURE_2D,texture);
            glTexImage2D(GL_TEXTURE_2D,0,rgba16f,w,h,0,GL_RGBA,GL_FLOAT,nullptr);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,clampEdge);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,clampEdge);
            gl_bind_framebuffer(GL_FRAMEBUFFER,fbo);
            gl_framebuffer_texture_2d(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,texture,0);
            width=height=0;
            if(gl_check_framebuffer_status(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE) throw std::runtime_error("Could not create the Artistic view's image buffers.");
            width=w;height=h;
        }
        void bind() const {gl_bind_framebuffer(GL_FRAMEBUFFER,fbo);glViewport(0,0,width,height);}
    };
    // The view and an image or video export keep separate buffers, so exporting does not
    // reallocate them twice per frame.
    struct Buffers {Target gas,web,scene,glow[levels];};

    GLuint gas_=0,copy_=0,blur_=0,post_=0,vao_=0,web_=0,webJoin_=0,webVao_=0,stream_=0,streamVao_=0;
    struct Uploaded {std::uint64_t id=0,used=0;GLuint buffer=0;};
    Uploaded uploaded_[7];
    std::uint64_t uses_=0;
    std::map<std::uint64_t,GLuint> pathBuffers_;
    // Under the streams, what they flow through steps back.
    static constexpr float underStreams=.45f;
    Buffers buffers_[2];

    static void uniform(GLuint p,char const* n,float v) {gl_uniform_1f(gl_get_uniform_location(p,n),v);}
    static void uniform(GLuint p,char const* n,int v) {gl_uniform_1i(gl_get_uniform_location(p,n),v);}
    static void uniform(GLuint p,char const* n,float x,float y) {gl_uniform_2f(gl_get_uniform_location(p,n),x,y);}
    static void uniform(GLuint p,char const* n,Vector v) {gl_uniform_3f(gl_get_uniform_location(p,n),v.x,v.y,v.z);}
    static void bind(GLuint p,char const* n,GLenum kind,GLuint texture,int slot) {
        gl_active_texture(texture0+slot);glBindTexture(kind,texture);uniform(p,n,slot);
    }
    void release() {
        for(GLuint p:{gas_,copy_,blur_,post_,web_,webJoin_,stream_}) if(p) gl_delete_program(p);
        for(GLuint v:{vao_,webVao_,streamVao_}) if(v) gl_delete_vertex_arrays(1,&v);
        for(auto& u:uploaded_) if(u.buffer) gl_delete_buffers(1,&u.buffer);
        for(auto& [id,buffer]:pathBuffers_) gl_delete_buffers(1,&buffer);
    }
    // The buffer that holds a moment, uploading it over the one used longest ago.
    GLuint uploaded(WebMoment const& m) {
        Uploaded* slot=&uploaded_[0];
        for(auto& u:uploaded_) {if(u.id==m.id) {slot=&u;break;} if(u.used<slot->used) slot=&u;}
        if(slot->id!=m.id) {
            if(!slot->buffer) gl_gen_buffers(1,&slot->buffer);
            gl_bind_buffer(GL_ARRAY_BUFFER,slot->buffer);
            gl_buffer_data(GL_ARRAY_BUFFER,static_cast<std::ptrdiff_t>(m.points->size()*sizeof(cosmic::DarkPoint)),m.points->data(),GL_DYNAMIC_DRAW);
            slot->id=m.id;
        }
        slot->used=++uses_;
        return slot->buffer;
    }
    // Adds the trails to the scene.
    void drawStreams(Buffers& b,PathView const& paths,ArtView const& v,ArtSettings const& s,int width,int height,bool overGas) {
        static auto divisor=reinterpret_cast<void(APIENTRY*)(GLuint,GLuint)>(glProc("glVertexAttribDivisor"));
        static auto instanced=reinterpret_cast<void(APIENTRY*)(GLenum,GLint,GLsizei,GLsizei)>(glProc("glDrawArraysInstanced"));
        if(!divisor || !instanced) throw std::runtime_error("Instanced drawing is unavailable.");
        // Keep the moments in use on the graphics card, and a few more for scrubbing.
        std::set<std::uint64_t> used;
        auto buffer=[&](PathMoment const& m) {
            used.insert(m.id);
            GLuint& name=pathBuffers_[m.id];
            if(!name) {
                gl_gen_buffers(1,&name);gl_bind_buffer(GL_ARRAY_BUFFER,name);
                gl_buffer_data(GL_ARRAY_BUFFER,static_cast<std::ptrdiff_t>(m.points->size()*sizeof(cosmic::DarkPoint)),m.points->data(),GL_STATIC_DRAW);
            }
            return name;
        };
        auto attribute=[&](GLuint slot,PathMoment const& m) {
            gl_bind_buffer(GL_ARRAY_BUFFER,buffer(m));gl_enable_vertex_attrib_array(slot);
            gl_vertex_attrib_pointer(slot,4,GL_UNSIGNED_SHORT,GL_TRUE,sizeof(cosmic::DarkPoint),nullptr);divisor(slot,1);
        };
        const auto count=static_cast<GLsizei>(paths.head[0].points->size());
        const float line=.75f*std::max(1.f,height/1080.f);
        b.scene.bind();glEnable(GL_BLEND);glBlendFunc(GL_ONE,GL_ONE);
        gl_use_program(stream_);gl_bind_vertex_array(streamVao_);
        uniform(stream_,"eye",v.eye);uniform(stream_,"forward",v.forward);uniform(stream_,"right",v.right);uniform(stream_,"up",v.up);uniform(stream_,"focus",v.focus);
        uniform(stream_,"viewport",float(width),float(height));uniform(stream_,"width",line);uniform(stream_,"depthShown",overGas?1.f:s.depth);
        uniform(stream_,"sliceWidth",overGas?v.slice:2.f);uniform(stream_,"slicePosition",overGas?v.slicePosition:0.f);
        uniform(stream_,"densityLow",cosmic::darkDensityLow);uniform(stream_,"densityRange",cosmic::darkDensityRange);
        uniform(stream_,"streamLight",s.streamLight*.334f/count);uniform(stream_,"endBlend",float(paths.blend));
        attribute(4,paths.head[0]);attribute(5,paths.head[1]);
        auto const& m=paths.moments;const double oldest=paths.time-paths.span;
        for(std::size_t i=0;i+1<m.size();++i) {
            const double from=m[i].time,h=m[i+1].time-from;
            if(h<=0 || from>=paths.time || m[i+1].time<=oldest) continue;
            const double low=std::max(0.,(oldest-from)/h),high=std::min(1.,(paths.time-from)/h);
            PathMoment const& p0=m[i?i-1:0];PathMoment const& p3=m[std::min(i+2,m.size()-1)];
            const int parts=std::clamp(static_cast<int>(std::ceil((high-low)*h/.15)),1,4);
            attribute(0,p0);attribute(1,m[i]);attribute(2,m[i+1]);attribute(3,p3);
            uniform(stream_,"gaps",Vector{float(from-p0.time),float(h),float(p3.time-m[i+1].time)});
            uniform(stream_,"shown",float(low),float(high));
            uniform(stream_,"age",float((from-oldest)/paths.span),float((from+h-oldest)/paths.span));uniform(stream_,"parts",float(parts));
            instanced(GL_TRIANGLES,0,6*parts,count);
        }
        glDisable(GL_BLEND);gl_bind_vertex_array(vao_);
        for(auto it=pathBuffers_.begin();it!=pathBuffers_.end() && pathBuffers_.size()>used.size()+24;) {
            if(used.contains(it->first)) {++it;continue;}
            gl_delete_buffers(1,&it->second);it=pathBuffers_.erase(it);
        }
    }
    // Glow, brightness and the final colors, into the output.
    void finish(Buffers& b,GLuint output,ArtSettings const& s,int width,int height) {
        // The glow keeps its share of the picture at any size.
        int shift=std::clamp(static_cast<int>(std::lround(std::log2(std::max(1.f,height/720.f)))),0,levels-6);
        gl_bind_vertex_array(vao_);gl_use_program(blur_);Target const* source=&b.scene;
        for(int i=0;i<=5+shift;++i) {
            b.glow[i].bind();bind(blur_,"source",GL_TEXTURE_2D,source->texture,0);
            uniform(blur_,"texel",1.f/source->width,1.f/source->height);glDrawArrays(GL_TRIANGLES,0,3);source=&b.glow[i];
        }
        gl_bind_framebuffer(GL_FRAMEBUFFER,output);glViewport(0,0,width,height);
        gl_use_program(post_);bind(post_,"scene",GL_TEXTURE_2D,b.scene.texture,0);
        bind(post_,"glowNear",GL_TEXTURE_2D,b.glow[1+shift].texture,1);bind(post_,"glowMiddle",GL_TEXTURE_2D,b.glow[3+shift].texture,2);
        bind(post_,"glowWide",GL_TEXTURE_2D,b.glow[5+shift].texture,3);
        uniform(post_,"exposure",s.exposure);uniform(post_,"glow",s.glow);glDrawArrays(GL_TRIANGLES,0,3);
        gl_bind_vertex_array(0);gl_active_texture(texture0);
    }
public:
    ArtRenderer() {
        try {
            gas_=program(cluster_art::vertex.c_str(),cluster_art::gasFragment.c_str());
            copy_=program(cluster_art::vertex.c_str(),cluster_art::copyFragment.c_str());
            blur_=program(cluster_art::vertex.c_str(),cluster_art::blurFragment.c_str());
            post_=program(cluster_art::vertex.c_str(),cluster_art::postFragment.c_str());
            web_=program(cluster_art::webVertex.c_str(),cluster_art::webFragment.c_str());
            webJoin_=program(cluster_art::vertex.c_str(),cluster_art::webJoinFragment.c_str());
            stream_=program(cluster_art::streamVertex.c_str(),cluster_art::streamFragment.c_str());
            gl_gen_vertex_arrays(1,&vao_);gl_gen_vertex_arrays(1,&webVao_);gl_gen_vertex_arrays(1,&streamVao_);
        } catch(...) {release();throw;}
    }
    ArtRenderer(ArtRenderer const&)=delete;
    ArtRenderer& operator=(ArtRenderer const&)=delete;
    ~ArtRenderer() {release();}

    // Draws into the framebuffer that is bound. field: the frame's gas, already on the GPU.
    void draw(GLuint field,cosmic::Frame const& frame,PathView const* paths,ArtView const& v,ArtSettings const& s,int width,int height,bool exported) {
        GLint output=0;glGetIntegerv(0x8CA6 /* GL_FRAMEBUFFER_BINDING */,&output);
        const bool cosmology=frame.cosmology.enabled;
        const float box=cosmology?2.f:frame.clusterBox;
        auto& b=buffers_[exported?1:0];
        gl_active_texture(texture0);
        // The gas is soft, so a large view draws it at half size.
        int divide=height>800 && !(exported && height<=1080)?2:1;
        b.gas.resize((width+divide-1)/divide,(height+divide-1)/divide);b.scene.resize(width,height);
        for(int i=0;i<levels;++i) b.glow[i].resize(width>>(i+1),height>>(i+1));
        glDisable(GL_BLEND);glDisable(GL_DEPTH_TEST);gl_bind_vertex_array(vao_);

        b.gas.bind();gl_use_program(gas_);bind(gas_,"field",texture3D,field,0);
        uniform(gas_,"eye",v.eye);uniform(gas_,"forward",v.forward);uniform(gas_,"right",v.right);uniform(gas_,"up",v.up);
        uniform(gas_,"viewport",float(b.gas.width),float(b.gas.height));
        uniform(gas_,"fadeStart",cosmology || box>2?.72f:.86f);
        uniform(gas_,"sliceWidth",v.slice);uniform(gas_,"slicePosition",v.slicePosition);uniform(gas_,"samples",v.samples);
        uniform(gas_,"gridSize",float(frame.grid));uniform(gas_,"boxScale",box*.5f);
        uniform(gas_,"backgroundDensity",cosmology?.065f:.004f*frame.gasDensity);uniform(gas_,"gain",(cosmology?1.1f:1.9f)*(paths?underStreams:1.f));
        glDrawArrays(GL_TRIANGLES,0,3);
        b.scene.bind();gl_use_program(copy_);bind(copy_,"source",GL_TEXTURE_2D,b.gas.texture,0);glDrawArrays(GL_TRIANGLES,0,3);
        if(paths) drawStreams(b,*paths,v,s,width,height,true);
        finish(b,static_cast<GLuint>(output),s,width,height);
    }
    // The dark matter at one time between two moments.
    void drawWeb(WebView const& web,PathView const* paths,ArtView const& v,ArtSettings const& s,int width,int height,bool exported) {
        GLint output=0;glGetIntegerv(0x8CA6 /* GL_FRAMEBUFFER_BINDING */,&output);
        auto& b=buffers_[exported?1:0];
        int below=0;for(int i=1;i<6;++i) below+=((height+(1<<i)-1)>>i)+16;
        gl_active_texture(texture0);
        b.web.resize(width+16+(width+1)/2,std::max(height,below));b.scene.resize(width,height);
        for(int i=0;i<levels;++i) b.glow[i].resize(width>>(i+1),height>>(i+1));
        glDisable(GL_DEPTH_TEST);
        auto sizes=[&](GLuint p) {uniform(p,"viewport",float(width),float(height));uniform(p,"atlas",float(b.web.width),float(b.web.height));};
        b.web.bind();glClearColor(0,0,0,0);glClear(GL_COLOR_BUFFER_BIT);
        const float count=static_cast<float>(web.at[1].points->size());
        gl_use_program(web_);sizes(web_);
        uniform(web_,"eye",v.eye);uniform(web_,"forward",v.forward);uniform(web_,"right",v.right);uniform(web_,"up",v.up);uniform(web_,"focus",v.focus);
        double gap[3];for(int k=0;k<3;++k) gap[k]=web.at[k+1].time-web.at[k].time;
        uniform(web_,"gaps",Vector{float(gap[0]),float(gap[1]),float(gap[2])});
        uniform(web_,"blend",gap[1]>0?float(std::clamp((web.time-web.at[1].time)/gap[1],0.,1.)):0.f);
        uniform(web_,"spacing",2/std::cbrt(count));uniform(web_,"particleLight",(paths?underStreams:1.f)*1.1f/count);uniform(web_,"depthShown",s.depth);
        uniform(web_,"densityLow",cosmic::darkDensityLow);uniform(web_,"densityRange",cosmic::darkDensityRange);
        gl_bind_vertex_array(webVao_);
        for(GLuint k=0;k<4;++k) {
            gl_bind_buffer(GL_ARRAY_BUFFER,uploaded(web.at[k]));gl_enable_vertex_attrib_array(k);
            gl_vertex_attrib_pointer(k,4,GL_UNSIGNED_SHORT,GL_TRUE,sizeof(cosmic::DarkPoint),nullptr);
        }
        glEnable(0x8642 /* GL_PROGRAM_POINT_SIZE */);glEnable(GL_BLEND);glBlendFunc(GL_ONE,GL_ONE);
        glDrawArrays(GL_POINTS,0,static_cast<GLsizei>(count));
        glDisable(GL_BLEND);gl_bind_vertex_array(vao_);
        b.scene.bind();gl_use_program(webJoin_);sizes(webJoin_);bind(webJoin_,"source",GL_TEXTURE_2D,b.web.texture,0);glDrawArrays(GL_TRIANGLES,0,3);
        if(paths) drawStreams(b,*paths,v,s,width,height,false);
        finish(b,static_cast<GLuint>(output),s,width,height);
    }
};
