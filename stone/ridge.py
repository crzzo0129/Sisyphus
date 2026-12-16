"""A fixed mountainous horizon in the inertial frame. No simulated contacts."""
import numpy as np
from scipy.ndimage import map_coordinates

VS="""#version 330 core
in vec3 pt, norm;
uniform mat4 vp;
out vec3 N,P;
void main() {
    N=norm;
    P=pt;
    gl_Position=vp*vec4(pt,1.);
}
"""

FS="""#version 330 core
uniform vec3 eye;
uniform sampler3D grain;
in vec3 N,P;
out vec4 color;
uniform int dusk;
float n(vec3 p){return texture(grain,p/96.).x;}
void main(){
   vec3 u=normalize(N);
   vec3 l=normalize(vec3(-.86,-.55,.4));
   float s=dot(u,l);
   float h=length(P-eye);
   float g=.48*n(P*.6)+.27*n(2.3*P)+.16*n(5.*P)+.09*n(11.*P);
   float sunlight=smoothstep(-.2,.45,s+ .55*(g-.5));
   vec3 back=vec3(.115,.228,.303);
   vec3 warm=vec3(.407,.421,.428);
   float a=smoothstep(.14,.64,u.z+.41*(g-.5));
   vec3 c=mix(back,warm,(.48+.31*a)*sunlight);
   c+=.093*(g-.5);
   float haz=clamp(.96-exp(-max(0.,h-7.)*.013),.15,.915);
   vec3 haze=mix(vec3(.639,.752,.783),vec3(.899,.848,.778),smoothstep(48.,128.,h));
   float valley=smoothstep(6.,-17.,P.z);
   c=mix(c,haze,clamp(haz+.32*valley,.13,.96));
   if (dusk==1) {
       vec3 key=normalize(vec3(.015,.98,.152));
       float side=smoothstep(.18,.67,dot(u,key)+.29*(g-.5));
       vec3 rock=mix(vec3(.066,.118,.168),vec3(.63,.356,.214),side*.82);
       rock+=.066*(g-.5);
       float fall=clamp(.985-exp(-max(0.,h-9.)*.009),.028,.948);
       float halo=pow(max(dot(key,normalize(P-eye)),.0),5.);
       vec3 cloud=mix(vec3(.426,.464,.529),vec3(1.,.686,.393),halo);
       float bank=.5*(1.-smoothstep(-13.,-1.,P.z));
       c=mix(rock,cloud,clamp(fall+bank,.08,.994))+.085*halo;
   }
   color=vec4(c,1.);
}
"""

def terrain(dx=.28):
    rng=np.random.default_rng(292)
    x,y=np.meshgrid(np.arange(-174.,174.,dx,dtype='f4'),np.arange(9.,167.,dx,dtype='f4'))
    def noise(s,u=x,v=y):
        arr=rng.normal(size=(257,257)).astype('f4')
        return map_coordinates(arr,(u/s,v/s),mode='wrap',order=3)
    base=(y-28.)*.104-7.35
    ridges=np.zeros_like(base)
    u=x+noise(16.)*2.3
    v=y-.28*u+noise(11.)*1.4
    for i,spacing in enumerate((26.,12.,6.,3.,1.5,.75,.375)):
        a=noise(spacing,u,v)
        ridges+=spacing**.93*(.68-np.sqrt(.036+a*a))*.344
    h=base+ridges+noise(20.)*2.1
    h=-1.5*np.logaddexp(-h/1.5,-(-16.+(y-10.)*.29)/1.5)
    step=dy=dx
    gy,gx=np.gradient(h,step,dy)
    xyz=np.stack([x,y,h],axis=-1)
    N=np.stack([-gx,-gy,np.ones_like(h)],axis=-1)
    N/=np.linalg.norm(N,axis=-1,keepdims=True)
    ny,nx=x.shape
    m=np.arange(nx*ny,dtype='i4').reshape(ny,nx)[:-1,:-1]
    idx=np.stack([m,m+1,m+1+nx,m,m+1+nx,m+nx],axis=2)
    return np.c_[xyz.reshape(-1,3),N.reshape(-1,3)].astype('f4'),idx.ravel()

class Ridge:
    def __init__(self,ctx):
        self.prog=p=ctx.program(vertex_shader=VS,fragment_shader=FS)
        p['grain'].value=1
        xyz,ix=terrain(.365)
        self.vao=ctx.vertex_array(p,[(ctx.buffer(xyz.tobytes()),'3f 3f','pt','norm')],ctx.buffer(ix.tobytes()))
    def render(self,vp,eye):
        self.prog['vp'].write(np.ascontiguousarray(vp.T,dtype='f4').tobytes())
        self.prog['eye'].value=tuple(eye)
        self.vao.render()
