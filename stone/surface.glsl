#version 330 core
uniform mat4 lightVP;
uniform sampler2DShadow uShadow;
uniform sampler3D grain;
uniform vec3 eye, light, up, ball;
uniform vec3 soleA, soleB, palmA, palmB;
uniform vec3 albedo;
uniform float radius, baseZ;
uniform int mode;
in vec3 p, n, local;
out vec4 color;
uniform int dusk;
float nois(vec3 x){return texture(grain,(x+.5)/96.).r;}
float fractal(vec3 x){
    float v=0., a=.52;
    for (int j=0;j<6;j++){
        v+=nois(x)*a;
        x=vec3(x.y*.71-x.x*.70,x.x*.71+x.y*.70,x.z)*2.11+vec3(-5,3,7);
        a*=.50;
    }
    return v;
}
float shadow(vec3 pos,vec3 N){
    vec4 clip=lightVP*vec4(pos+N*.0018,1.);
    vec3 c=clip.xyz/clip.w*.5+.5;
    vec2 d=vec2(1.)/vec2(textureSize(uShadow,0));
    if (c.x<.002 || c.x>.998 || c.y<.002 || c.y>.998 || c.z>1.)return 1.;
    float s=0.;
    float off=.00009;
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
        s+=texture(uShadow,vec3(c.xy+vec2(i,j)*d*1.25,c.z-off));
    }
    return s/9.;
}
float dtick(float x,float width){
    float a=max(fwidth(x)*.66,.00002);
    return 1.-smoothstep(max(0.,width-a),width+a,abs(x));
}
float d2(vec2 x){return dot(x,x);}
float soft(vec2 x,vec2 s){return exp(-d2(x/s));}
float occlude(vec3 center,float r){
    vec3 v=p-center;
    return clamp(1.-dot(v,v)/(r*r),0.,1.);
}
vec3 bump(vec3 N, float h) {
    vec3 dx=dFdx(p),dy=dFdy(p);
    vec3 a=cross(dy,N), b=cross(N,dx);
    float det=dot(dx,a);
    vec3 grad=(dFdx(h)*a+dFdy(h)*b);
    return normalize(abs(det)*N-sign(det)*grad);
}
void main(){
    vec3 N=normalize(n);
    vec3 V=normalize(eye-p);
    vec3 C=albedo;
    float gloss=.32, power=48., oc=1.;
    vec3 H=normalize(V+light);
    float vis=shadow(p,N);
    if(mode==1){
        // Stone in object coordinates. It follows the simulated rotation exactly.
        vec3 x=local;
        vec3 w=vec3(fractal(x*5.2),fractal(x*6.2+7.),fractal(x*6.5+17.))-.5;
        vec3 y=vec3(x.x*.76+x.y*.33-x.z*.42,x.y-.2*x.x,x.z*.87+x.x*.37);
        y+=w*.125;
        float f=fractal(y*6.4);
        float g=fractal((y+.026*w)*32.);
        float d=fractal(x*167.);
        float b=nois(x*336.);
        float l=y.z*6.1+y.x*1.1+.62*(g-.5)+.2*(d-.5);
        float beds=cos(l*6.283);
        float vein=(1.-smoothstep(.009,.045,abs(fract(l*.39+.1)-.5)))*smoothstep(.24,.66,f);
        float quartz=smoothstep(.66,.8,d)*smoothstep(.45,.72,g);
        float t=smoothstep(.22,.79,.51*f+.31*g+.18*d+.032*beds);
        C=mix(vec3(.051,.057,.068),vec3(.285,.264,.252),t);
        C=mix(C,vec3(.34,.218,.125),smoothstep(.61,.79,f)*.52);
        C+=vec3(.13,.112,.088)*vein+vec3(.17,.149,.126)*quartz;
        C+=.046*(d-.5)+.037*(b-.5)+.07*(g-.5);
        // A sparse, worn ochre survey mark makes rotation legible.
        vec3 axis=normalize(vec3(.88,.18,.44));
        float band=abs(dot(x,axis)+.22);
        float paint=dtick(band,.008)*smoothstep(.33,.53,d)*smoothstep(.3,.47,g);
        C=mix(C,vec3(.825,.45,.105),.74*paint);
        float height=.0042*f+.00325*g+.0011*d+.00025*b+.00035*vein;
        N=bump(N,height);
        gloss=.032;
        power=7.;
        oc*=1.-.54*exp(-7.*max(0.,p.z-(ball.z-radius)));
        oc*=1.-.41*occlude(palmA,.137)-.41*occlude(palmB,.137);
    }else if(mode==2){
        // Sandblasted ramp. The markings are paint only, outside the feet.
        vec3 v=vec3(p.xy,2.4);
        float a=fractal(v*1.07),b=fractal(v*18.),c=nois(v*151.);
        float aa=abs(p.y), X=p.x;
        float seam=abs(fract(X+.5)-.5);
        float gl=dtick(seam,.0032);
        float edge=dtick(aa-.974,.013);
        float ruler=dtick(aa-.93,.026)*dtick(fract(5.*X+.5)-.5,.019);
        ruler=max(ruler,dtick(aa-.875,.092)*dtick(seam,.007));
        float stripe=dtick(aa-1.262,.023);
        C=vec3(.227,.227,.22)+.085*(a-.5)+.072*(b-.5)+.042*(c-.5);
        C*=1.-.24*gl;
        C=mix(C,vec3(.845,.805,.695),max(edge,.92*ruler)*smoothstep(.12,.47,c*.18+.82*b));
        C=mix(C,vec3(.98,.53,.087),stripe*.94);
        if (dusk==1) {
            C=vec3(.15,.15,.154)+.106*(a-.5)+.087*(b-.5)+.071*(c-.5);
            C*=1.-.3*gl;
            C=mix(C,vec3(.927,.492,.12),max(stripe, .55*ruler)*.79);
        }
        C*=1.-.22*smoothstep(1.28,1.35,aa);
        vec3 contactOffset=(p-ball)-N*dot(p-ball,N);
        oc*=1.-.76*clamp(1.-dot(contactOffset,contactOffset)/(.17*.17),0.,1.);
        oc*=1.-.42*clamp(1.-dot(contactOffset,contactOffset)/(.49*.49),0.,1.);
        oc*=1.-.59*soft(p.xy-soleA.xy,vec2(.133,.059))*exp(-max(0.,soleA.z-baseZ-.012)*21.);
        oc*=1.-.59*soft(p.xy-soleB.xy,vec2(.133,.059))*exp(-max(0.,soleB.z-baseZ-.012)*21.);
        oc*=1.-.34*soft(p.xy-soleA.xy,vec2(.24,.128));
        oc*=1.-.34*soft(p.xy-soleB.xy,vec2(.24,.128));
        N=bump(N,.00018*c+.0008*b);
        gloss=.034;
        power=12.;
    }else if(mode==3){
        C*=.87+.23*fractal(p*21.);
        C*=1.-.19*dtick(fract(p.x+.5)-.5,.004);
        gloss=.05;
    }else{
        float fres=pow(1.-max(0.,dot(N,V)),4.);
        C+=.062*fres;
        if(mode==4){
            gloss=.55;
            power=94.;
        }else if (mode==5){
            gloss=.09;
            power=23.;
        }else{
            gloss=.47;
            power=63.;
        }
        oc*=1.-.39*exp(-26.*max(0.,p.z-baseZ));
        oc*=1.-.32*exp(-15.*max(0.,length(p-ball)-radius));
    }
    float ndl=max(0.,dot(N,light));
    float hem=.5+.5*dot(N,up);
    vec3 amb=mix(vec3(.295,.245,.21),vec3(.442,.555,.72),hem);
    vec3 sun=vec3(1.375,1.141,.85);
    if (dusk==1) {
        amb=mix(vec3(.301,.184,.139),vec3(.358,.505,.746),hem);
        amb+=.24*max(dot(N,normalize(vec3(-.365,-.783,.494))),.0)*vec3(.9,.88,.8);
        sun=vec3(3.4,1.64,.511);
        if(mode==1){ C*=vec3(.764,.709,.687); }
    }
    float spec=gloss*pow(max(0.,dot(N,H)),power);
    float edge=pow(max(0.,1.-abs(dot(N,V))),3.);
    float rim=pow(max(0.,dot(N,normalize(vec3(.53,.85,.41)))),2.)*edge;
    vec3 lit=max(C,vec3(.001))*(amb*oc+vis*ndl*sun*mix(.4,1.,oc))+sun*spec*vis+.15*rim;
    if (dusk==1) {
        float wrap=pow(max(dot(N,normalize(light+.39*up)),0.),2.6)*edge;
        lit+=vec3(1.,.512,.28)*wrap*.33*vis;
        if(mode==2)lit+=vec3(1.,.515,.19)*.33*pow(max(dot(N,H),0.),12.)*vis;
    }
    lit=lit/(1.+.425*lit);
    lit=pow(lit,vec3(1./2.19));
    lit=clamp((lit-.427)*1.075+.427,0.,1.);
    color=vec4(lit,1.);
}
