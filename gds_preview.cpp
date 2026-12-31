// Transient, read-only first view. No geometry from this helper reaches CAD or exposure.
// The full reader independently validates the library and replaces this approximation.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory_resource>
#include <fcntl.h>
#include <io.h>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using Byte = unsigned char;
constexpr int N = 1024;
// One preview per process. Keep GQV1 on stdout and flush stage changes immediately.
void progress(int percent, bool milestone=false) {
    using Clock = std::chrono::steady_clock;
    static int last=-1;
    static Clock::time_point sent;
    if(percent<=last) return;
    auto now=Clock::now();
    if(!milestone && now-sent<std::chrono::milliseconds(40)) return;
    std::fprintf(stderr,"PROGRESS %d\n",percent);
    std::fflush(stderr);
    last=percent;
    sent=now;
}
constexpr double INF = std::numeric_limits<double>::infinity();
void check(bool ok) { if (!ok) throw 1; }
uint16_t word(const Byte* p) { return uint16_t(p[0] * 256 + p[1]); }
int32_t integer(const Byte* p) {
    return int32_t((uint32_t(word(p)) << 16) | word(p+2));
}
double real8(const Byte* p) {
    uint64_t m = 0;
    for (int k = 1; k <= 7; ++k) m = m*256 + p[k];
    return std::ldexp((p[0]&128) ? -double(m) : double(m), 4*((p[0]&127)-64)-56);
}
// One shared budget includes temporary allocations during vector growth.
// Falling back to the full reader is preferable to exhausting RAM on an overview.
class Budget final : public std::pmr::memory_resource {
    size_t free_bytes=256ull<<20;
    void* do_allocate(size_t n, size_t alignment) override {
        if(n>free_bytes) throw std::bad_alloc();
        void* result=std::pmr::new_delete_resource()->allocate(n,alignment);
        free_bytes-=n;
        return result;
    }
    void do_deallocate(void* p,size_t n,size_t alignment) override {
        std::pmr::new_delete_resource()->deallocate(p,n,alignment);free_bytes+=n;
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this==&other;
    }
};

struct Point { double x=0, y=0; };
struct Box {
    double x=INF, y=INF, u=-INF, v=-INF;
    void add(double a, double b) {
        x=std::min(x,a); y=std::min(y,b); u=std::max(u,a); v=std::max(v,b);
    }
    void include(Box b) { if (b.x<=b.u) { add(b.x,b.y); add(b.u,b.v); } }
};
struct Matrix {
    double a=1,b=0,c=0,d=1,x=0,y=0;
    Point apply(double i,double j) const { return {a*i+b*j+x,c*i+d*j+y}; }
    Box map(Box r) const {
        if (r.u<r.x) return {};
        Box out;
        for (double i : {r.x,r.u}) for(double j : {r.y,r.v}) {
            auto p=apply(i,j); out.add(p.x,p.y);
        }
        return out;
    }
    Matrix times(Matrix m) const {
        auto p=apply(m.x,m.y);
        return {a*m.a+b*m.c,a*m.b+b*m.d,c*m.a+d*m.c,c*m.b+d*m.d,p.x,p.y};
    }
};
struct Cell;
struct Ref {
    Cell* child=nullptr;
    Matrix m;
    Point col,row;
    unsigned nx=1,ny=1;
    Matrix at(unsigned i, unsigned j) const {
        Matrix r=m;
        r.x+=i*col.x+j*row.x; r.y+=i*col.y+j*row.y;
        return r;
    }
    Box bounds() const;
};
struct Cell {
    std::pmr::string name;
    bool defined=false, child=false;
    int state=0, height=1;
    double count=0;
    Box bounds;
    std::pmr::vector<std::array<int32_t,4>> boxes;
    std::pmr::vector<Ref> refs;
    std::pmr::vector<Box> paths;
    void finish(int depth) {
        check(depth<=64 && defined && state!=1);
        if (state==2) { check(depth+height-1<=64); return; }
        state=1;
        for (const auto& r:refs) {
            r.child->finish(depth+1);
            height=std::max(height,1+r.child->height);
            if (!r.child->count) continue;
            count+=r.child->count*r.nx*r.ny;
            bounds.include(r.bounds());
        }
        check(std::isfinite(count));
        state=2;
    }
};
Box Ref::bounds() const {
    Box b;
    for(auto i:{0u,nx-1}) for(auto j:{0u,ny-1})
        b.include(at(i,j).map(child->bounds));
    return b;
}

struct Library {
    std::pmr::unordered_map<std::pmr::string,Cell> cells;
    Cell* current=nullptr;
    double dbu=0,mag=1,angle=0,width=0;
    bool flip=false,xy=false;
    int kind=-1, pathType=0;
    double startExt=0,endExt=0;
    size_t geometries=0, references=0, stride=1;
    Ref ref;
    Cell* named(const Byte* p, size_t len) {
        if (len && !p[len-1]) --len;
        check(len>0 && len<=512 && cells.size()<200000);
        std::pmr::string name(reinterpret_cast<const char*>(p), len);
        auto& cell=cells[name]; cell.name=name;
        return &cell;
    }
    void coords(const Byte* p,size_t length) {
        check(current && kind>=0 && !xy && length>=8 && length%8==0);
        xy=true;
        if (kind==10 || kind==11) {
            check(length==(kind==10 ? 8u : 24u) && ref.nx && ref.ny);
            double x=integer(p),y=integer(p+4);
            double a=mag*std::cos(angle), b=mag*std::sin(angle);
            ref.m={a,flip?b:-b,b,flip?-a:a,x,y};
            if(kind==11) {
                ref.col={(integer(p+8)-x)/ref.nx,(integer(p+12)-y)/ref.nx};
                ref.row={(integer(p+16)-x)/ref.ny,(integer(p+20)-y)/ref.ny};
            }
        } else if(kind==8 || kind==9 || kind==45) {
            check(length>=(kind==9 ? 16u : 32u));
            auto x=integer(p),y=integer(p+4),u=x,v=y;
            for(size_t k=8;k<length;k+=8) {
                auto i=integer(p+k),j=integer(p+k+4);
                x=std::min(x,i); u=std::max(u,i); y=std::min(y,j); v=std::max(v,j);
            }
            auto& c=*current;
            // Uniformly thin only the drawing list. Always include every source extent.
            bool keep=(geometries++ % stride)==0;
            if (kind==9) {
                double pad=width*.5;
                Box shape{x-pad,y-pad,u+pad,v+pad};
                // Horizontal/vertical straight paths have explicit end caps.
                // Bent paths keep a conservative box in this provisional view.
                check(pathType==0 || pathType==1 || pathType==2 || pathType==4);
                double from=pathType==4 ? startExt : (pathType ? pad : 0.);
                double to=pathType==4 ? endExt : (pathType ? pad : 0.);
                if(length==16 && y==v) {
                    if(integer(p)>integer(p+8)) std::swap(from,to);
                    shape.x=x-from; shape.u=u+to;
                } else if(length==16 && x==u) {
                    if(integer(p+4)>integer(p+12)) std::swap(from,to);
                    shape.y=y-from; shape.v=v+to;
                } else if(pathType==4) {
                    double d=std::max({0.,from,to})+pad;
                    shape={x-d,y-d,u+d,v+d};
                }
                check(shape.x<=shape.u && shape.y<=shape.v);
                c.bounds.include(shape);
                if(keep || c.paths.empty()) c.paths.push_back(shape);
            } else {
                c.bounds.add(x,y);c.bounds.add(u,v);
                if(keep || c.boxes.empty()) c.boxes.push_back({x,y,u,v});
            }
            c.count+=1;
        }
    }
    bool record(int type,int format,const Byte* p,size_t size) {
        switch(type) {
        case 3: check(size==16 && format==5);
            dbu=real8(p+8)*1e9; check(dbu>0 && std::isfinite(dbu)); break;
        case 4: check(!current && kind==-1 && dbu>0 && size==0); return true;
        case 6: check(!current && kind==-1); current=named(p,size);
            check(!current->defined); current->defined=true; break;
        case 7: check(current && kind==-1); current=nullptr; break;
        case 8: case 9: case 10: case 11: case 12: case 21: case 45:
            check(current && kind==-1); kind=type; xy=flip=false;
            angle=width=startExt=endExt=0; mag=1; pathType=0;
            if (type==10 || type==11) ref=Ref{};
            break;
        case 33: check(size==2);pathType=word(p);break;
        case 48: check(size==4);startExt=integer(p);break;
        case 49: check(size==4);endExt=integer(p);break;
        case 15: check(size==4); width=integer(p); check(width>=0); break;
        case 16: check(format==3); coords(p,size); break;
        case 17:
            check(current && kind>=0 && xy);
            if (kind==10 || kind==11) {
                check(ref.child && ++references<=1000000);
                current->refs.push_back(ref);
            }
            kind=-1;break;
        case 18: check(kind==10 || kind==11);
            ref.child=named(p,size);ref.child->child=true;break;
        case 19: check(size==4 && kind==11);
            ref.nx=word(p);ref.ny=word(p+2);check(ref.nx && ref.ny);break;
        case 26: check(size==2 && !(word(p)&0x7fff)); flip=word(p)!=0; break;
        case 27: check(size==8);mag=real8(p);check(mag>0 && mag<1e12);break;
        case 28: check(size==8);angle=real8(p)*0.017453292519943295;break;
        }
        return false;
    }
    Cell* read(FILE* input) {
        check(!_fseeki64(input,0,SEEK_END));
        auto size=_ftelli64(input);
        check(size>=8 && !_fseeki64(input,0,SEEK_SET));
        stride=1+size/(512ll*1024*1024);
        progress(0,true);
        int64_t bytesRead=0;
        std::pmr::vector<Byte> buffer(2<<20);
        size_t start=0,end=0;
        bool first=true;
        while(true) {
            if(end-start<65536 && !feof(input)) {
                std::memmove(buffer.data(),buffer.data()+start,end-start);
                end-=start;start=0;
                auto n=fread(buffer.data()+end,1,buffer.size()-end,input);
                check(!ferror(input));
                end+=n;
                bytesRead+=n;
                progress(int(75.0*std::min(bytesRead,size)/size), first || bytesRead==size);
            }
            check(end-start>=4);
            auto p=buffer.data()+start;
            size_t len=word(p);
            check(len>=4 && !(len%2) && len<=end-start);
            if(first) { check(len==6 && !p[2] && p[3]==2);first=false; }
            if(record(p[2],p[3],p+4,len-4)) break;
            start+=len;
        }
        progress(78,true); // Resolve hierarchy after ENDLIB, ignoring any padding.
        Cell* top=nullptr;
        for(auto& pair:cells) {
            auto& c=pair.second; c.finish(1);
            if(!c.child && c.count && (!top || c.count>top->count ||
                (c.count==top->count && c.name<top->name))) top=&c;
        }
        check(top!=nullptr);
        return top;
    }
};

struct Image {
    std::pmr::vector<int64_t> diff=std::pmr::vector<int64_t>((N+1)*(N+1));
    size_t remaining=14000000;
    void paint(Box b) {
        check(std::isfinite(b.x) && std::isfinite(b.u) && std::isfinite(b.y) && std::isfinite(b.v));
        int x=int(std::clamp(b.x,0.,N-1.)), y=int(std::clamp(b.y,0.,N-1.));
        int u=std::max(x+1,int(std::ceil(std::clamp(b.u,0.,double(N)))));
        int v=std::max(y+1,int(std::ceil(std::clamp(b.v,0.,double(N)))));
        auto a=y*(N+1), c=v*(N+1);
        diff[a+x]++;diff[a+u]--;diff[c+x]--;diff[c+u]++;
    }
    void draw(const Cell& c, Matrix m,int depth=1) {
        check(depth<=64);
        size_t cost=c.boxes.size()+c.paths.size();
        if(!remaining || cost>remaining) { paint(m.map(c.bounds)); return; }
        remaining-=cost;
        for(const auto& b:c.paths) paint(m.map(b));
        for(auto& b:c.boxes) {
            if(!m.b && !m.c && m.a>0 && m.d>0) {
                paint({m.a*b[0]+m.x,m.d*b[1]+m.y,m.a*b[2]+m.x,m.d*b[3]+m.y});
            } else paint(m.map({double(b[0]),double(b[1]),double(b[2]),double(b[3])}));
        }
        for(auto& r:c.refs) {
            if(!remaining) { paint(m.map(c.bounds)); return; }
            --remaining;
            if(!r.child->count) continue;
            auto instance=m.times(r.m).map(r.child->bounds);
            uint64_t copies=uint64_t(r.nx)*r.ny;
            if(copies>std::min<size_t>(remaining,65536) ||
               (copies>4096 && std::max(instance.u-instance.x,instance.v-instance.y)<1)) {
                paint(m.map(r.bounds()));continue;
            }
            for(unsigned i=0;i<r.nx;++i) for(unsigned j=0;j<r.ny;++j) {
                if(!remaining) { paint(m.map(c.bounds));return; }
                --remaining;
                auto t=m.times(r.at(i,j));
                auto frame=t.map(r.child->bounds);
                if(std::max(frame.u-frame.x,frame.v-frame.y)<=2) paint(frame);
                else draw(*r.child,t,depth+1);
            }
        }
    }
    void output(Cell* top,double dbu) {
        Box b=top->bounds;
        double bounds[]={b.x*dbu,b.y*dbu,b.u*dbu,b.v*dbu};
        for(double z:bounds)check(std::isfinite(z) && std::abs(z)<1e16);
        check(bounds[2]>bounds[0] && bounds[3]>bounds[1]);
        double ax=N/(b.u-b.x), ay=N/(b.v-b.y);
        progress(82,true);
        draw(*top,{ax,0,0,ay,-b.x*ax,-b.y*ay});
        progress(94,true);
        std::pmr::vector<Byte> data(N*N);
        for(int j=0;j<N;++j) {
            int64_t sum=0;
            for(int i=0;i<N;++i) {
                auto k=j*(N+1)+i;
                sum+=diff[k]; diff[k]=sum+(j?diff[k-N-1]:0);
                auto count=diff[k];
                if(count>0) data[(N-1-j)*N+i]=Byte(std::min(255.,60+30*std::log2(double(count))));
            }
            if((j+1)%64==0) progress(94+4*(j+1)/N);
        }
        progress(99,true);
        check(_setmode(_fileno(stdout),_O_BINARY)!=-1);
        uint32_t len=uint32_t(top->name.size());
        auto send=[](const void* p,size_t n){ check(fwrite(p,1,n,stdout)==n); };
        send("GQV1",4); send(bounds,sizeof bounds); send(&len,sizeof len);
        send(top->name.data(),len); send(data.data(),data.size());
        check(fflush(stdout)==0);
        progress(100,true);
    }
};
}
int wmain(int argc, wchar_t** argv) {
    if(argc!=2) return 2;
    static Budget budget;
    std::pmr::set_default_resource(&budget);
    try {
        FILE* file=nullptr;
        if(_wfopen_s(&file,argv[1],L"rb") || !file) return 3;
        Library lib;
        auto top=lib.read(file);
        fclose(file);
        Image().output(top,lib.dbu);
        return 0;
    } catch(...) { return 4; }
}
