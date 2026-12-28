#pragma once
// CAst: the moments of a forming web that the view can show, and the ones beside them for
// smooth motion. Included by cast_cluster_flow.cpp inside its anonymous namespace.
struct WebMoment {
    double time=0,scale=1;
    std::uint64_t id=0; // The renderer keeps uploaded moments by it.
    cosmic::DarkPoints points;
    cosmic::DarkPoints paths; // Gas tracers, live only; a recording's are in recordedPaths_.
};
// Consecutive moments of the gas tracers: together, the paths they took.
struct PathMoment {double time=0;std::uint64_t id=0;cosmic::DarkPoints points;};
struct PathView {
    std::vector<PathMoment> moments;
    double time=0,span=0;    // The trails end at time and reach back over span.
    double blend=0;          // Where time lies between the last two of head.
    PathMoment head[2];
};
// The moments around a time: at[1] and at[2] enclose it, the outer two give the direction of motion.
struct WebView {
    WebMoment at[4];
    double time=0;
    bool ready() const {return at[1].points && at[2].points;}
};

class WebTimeline {
    static std::uint64_t nextId() {static std::uint64_t id=0;return ++id;}
    std::vector<WebMoment> moments_; // Of a recording, without points: those load as needed.
    // Recording only.
    std::unique_ptr<cosmic::CacheReader> reader_;
    std::map<int,cosmic::DarkPoints> loaded_;
    std::vector<int> wanted_;
    std::vector<cosmic::DarkPoints> recordedPaths_;
    int pathLimit_=0;
    bool pathsWanted_=false;
    std::string error_;
    std::mutex mutex_;
    std::condition_variable_any changed_;
    std::jthread loader_; // Last, so it stops before what it uses goes away.

    int nextDark() const {
        for(int i:wanted_) if(!loaded_.contains(i)) return i;
        return -1;
    }
    int nextPaths() const {
        if(!pathLimit_) return -1;
        auto found=std::ranges::find(recordedPaths_,nullptr);
        return found==recordedPaths_.end()?-1:static_cast<int>(found-recordedPaths_.begin());
    }
    void load(std::stop_token stop) {
        std::unique_lock lock(mutex_);
        while(!stop.stop_requested()) {
            const int next=nextDark();
            if(next<0 && error_.empty() && pathsWanted_) if(int path=nextPaths();path>=0) {
                // All paths, once streams are switched on; dark matter for the view goes first.
                lock.unlock();
                cosmic::DarkPoints points;std::string error;
                try {points=reader_->readPaths(path,pathLimit_);} catch(std::exception const& e) {error=e.what();}
                lock.lock();
                if(error.empty()) recordedPaths_[path]=points; else error_=error;
                changed_.notify_all();
                continue;
            }
            if(next<0 || !error_.empty()) {changed_.wait(lock,stop,[&] {return error_.empty() && (nextDark()>=0 || (pathsWanted_ && nextPaths()>=0));});continue;}
            lock.unlock();
            cosmic::DarkPoints points;std::string error;
            try {points=reader_->readDark(next);} catch(std::exception const& e) {error=e.what();}
            lock.lock();
            if(error.empty()) loaded_[next]=points; else error_=error;
            // Keep what is wanted and a few others for scrubbing back.
            while(loaded_.size()>14) {
                auto spare=std::ranges::find_if(loaded_,[&](auto const& item){return std::ranges::find(wanted_,item.first)==wanted_.end();});
                if(spare==loaded_.end()) break;
                loaded_.erase(spare);
            }
            changed_.notify_all();
        }
    }
    int before(double time) const {
        auto after=std::ranges::upper_bound(moments_,time,{},&WebMoment::time);
        return std::clamp(static_cast<int>(after-moments_.begin())-1,0,std::max(0,static_cast<int>(moments_.size())-2));
    }
public:
    static constexpr int pathCount=60000;
    WebTimeline()=default;
    explicit WebTimeline(std::string const& path):reader_(std::make_unique<cosmic::CacheReader>(path)) {
        for(int i=0;i<reader_->info().frames;++i) {
            auto m=reader_->moment(i);
            if(i && m.time<=moments_.back().time) throw std::runtime_error("The recording's times are out of order.");
            moments_.push_back({m.time,m.scaleFactor,nextId(),{},{}});
        }
        // Long recordings keep fewer paths, so that all of them fit in memory.
        pathLimit_=std::min({reader_->info().tracers,pathCount,static_cast<int>(3.e8/sizeof(cosmic::DarkPoint)/count())});
        recordedPaths_.resize(moments_.size());
        loader_=std::jthread([this](std::stop_token stop){load(stop);});
    }
    bool empty() const {return moments_.empty();}
    bool hasDark() const {return reader_?reader_->info().dark>0:!empty();}
    bool hasPaths() const {return reader_?pathLimit_>0:!empty() && moments_.back().paths && !moments_.back().paths->empty();}
    int count() const {return static_cast<int>(moments_.size());}
    double first() const {return empty()?0:moments_.front().time;}
    double last() const {return empty()?0:moments_.back().time;}
    double lastScale() const {return empty()?0:moments_.back().scale;}
    std::string error() {std::lock_guard lock(mutex_);return error_;}
    void clear() {moments_.clear();}
    // A new state of the live run. span: how long the whole run lasts; older moments are thinned
    // so that all of it fits in memory.
    void add(double time,double scale,cosmic::DarkPoints points,cosmic::DarkPoints paths,double span) {
        if(!points || points->empty()) return;
        if(!empty() && time<last()) clear();
        if(!empty() && time==last()) {moments_.back()={time,scale,nextId(),std::move(points),std::move(paths)};return;}
        const double room=std::clamp(4.e8/(points->size()*sizeof(cosmic::DarkPoint)),16.,120.);
        moments_.push_back({time,scale,nextId(),std::move(points),std::move(paths)});
        // The newest few stay, for smooth live motion.
        const int i=count()-6;
        if(i>0 && moments_[i].time-moments_[i-1].time<span/room) moments_.erase(moments_.begin()+i);
    }
    double scaleAt(double time) const {
        if(empty()) return 1;
        if(count()==1) return moments_[0].scale;
        auto const& a=moments_[before(time)];auto const& b=moments_[before(time)+1];
        return std::lerp(a.scale,b.scale,std::clamp((time-a.time)/(b.time-a.time),0.,1.));
    }
    double timeAt(double index) const {
        if(empty()) return 0;
        index=std::clamp(index,0.,count()-1.);int i=std::min(static_cast<int>(index),std::max(0,count()-2));
        return count()==1?first():std::lerp(moments_[i].time,moments_[i+1].time,index-i);
    }
    double indexAt(double time) const {
        if(count()<2) return 0;
        int i=before(time);
        return i+std::clamp((time-moments_[i].time)/(moments_[i+1].time-moments_[i].time),0.,1.);
    }
    // False while a recording is still loading that time. wait: an export needs it now.
    bool select(double time,bool wait,WebView& view) {
        if(empty()) return false;
        const int i=before(time),end=count()-1,want[4]={std::max(i-1,0),i,std::min(i+1,end),std::min(i+2,end)};
        WebView found;found.time=std::clamp(time,first(),last());
        for(int k=0;k<4;++k) found.at[k]=moments_[want[k]];
        if(reader_) {
            std::unique_lock lock(mutex_);
            wanted_.assign(want,want+4);
            for(int k=i+3;k<=std::min(i+8,end);++k) wanted_.push_back(k);
            changed_.notify_all();
            auto all=[&] {return std::ranges::all_of(want,[&](int k){return loaded_.contains(k);});};
            if(wait) changed_.wait(lock,[&] {return all() || !error_.empty();});
            if(!all()) {if(wait) throw std::runtime_error(error_);return false;}
            for(int k=0;k<4;++k) found.at[k].points=loaded_[want[k]];
        }
        view=std::move(found);
        return true;
    }
    // The paths that end at a time. While a recording loads, as far back as they are ready.
    bool paths(double time,double span,bool wait,PathView& view) {
        if(count()<2 || !hasPaths()) return false;
        time=std::clamp(time,first(),last());
        const int end=count()-1,here=before(time),start=std::max(before(time-span)-1,0);
        // Very long recordings skip moments; always the same ones, so trails stay still.
        const int stride=1+(here-start)/110;
        std::vector<int> want;
        for(int i=start/stride*stride;;i+=stride) {want.push_back(std::min(i,end));if(i>=here+1+stride || i>=end) break;}
        PathView found;found.time=time;found.span=span;
        std::unique_lock lock(mutex_);
        auto at=[&](int i) {return reader_?recordedPaths_[i]:moments_[i].paths;};
        if(reader_) {
            if(!pathsWanted_) {pathsWanted_=true;changed_.notify_all();}
            if(wait) {
                changed_.wait(lock,[&] {return !error_.empty() || (std::ranges::all_of(want,[&](int i){return at(i)!=nullptr;}) && at(here) && at(here+1));});
                if(!error_.empty()) throw std::runtime_error(error_);
            }
        }
        if(!at(here) || !at(here+1)) return false;
        for(int i:want) {
            auto points=at(i);
            if(!points || (!found.moments.empty() && points->size()!=found.moments[0].points->size())) {found.moments.clear();if(!points) continue;}
            found.moments.push_back({moments_[i].time,moments_[i].id|(1ull<<62),points});
        }
        for(int k=0;k<2;++k) found.head[k]={moments_[here+k].time,moments_[here+k].id|(1ull<<62),at(here+k)};
        found.blend=std::clamp((time-found.head[0].time)/(found.head[1].time-found.head[0].time),0.,1.);
        if(found.moments.size()<2 || found.head[0].points->size()!=found.moments.back().points->size()) return false;
        view=std::move(found);
        return true;
    }
};
