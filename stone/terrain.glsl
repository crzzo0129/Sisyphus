#version 330 core
uniform sampler3D grain;
uniform mat3 camera;
uniform vec3 sun;
uniform vec2 fov;
in vec2 st;
out vec4 color;
uniform int dusk;

float n(vec3 p) {return textureLod(grain,(p+.5)/96.,0.).x;}
float f(vec3 p) {
    float s=0., a=.54;
    for(int i=0;i<6;i++) {
        s+=a*n(p);
        p=2.04*vec3(p.y*.8-p.x*.6,p.x*.8+p.y*.6,p.z)+vec3(11,6,5);
        a*=.51;
    }
    return s;
}
float ridge(float x, float l) {
    vec3 p=vec3(x*(2.25+l*.3),l*47.1+2.9,19.3);
    float a=.54,h=0.;
    for(int i=0;i<7;i++){
        h+=a*(1.-abs(2.*n(p)-1.));
        p=p*2.12+vec3(10.,7.,2.);
        a*=.47;
    }
    return h;
}
void main() {
    vec3 r=normalize(camera*vec3(st*fov,1.));
    float x=atan(r.x,r.y), z=asin(r.z);
    float light=clamp(dot(sun,r),0.,1.);
    float cloud=f(vec3(2.9*r.xy/(max(.008,r.z*.87+.3)),8.));
    vec3 white=vec3(1.,.885,.72), horizon=vec3(.94,.88,.78);
    vec3 sky=mix(horizon,vec3(.197,.443,.621),smoothstep(-.085,.28,z));
    sky+=vec3(.07,.048,.025)*pow(light,7.);
    sky=mix(sky,white, .66*smoothstep(.465,.79,cloud)*smoothstep(-.05,.35,z));
    if (dusk==1) {
        horizon=mix(vec3(.76,.59,.5),vec3(1.,.697,.422),pow(light,5.));
        sky=mix(horizon,vec3(.158,.279,.409),smoothstep(-.018,.41,z));
        float wind=f(vec3(r.x*3.4,(r.y+r.z*1.5)*7.0,1.7+r.z*9.5));
        float whisp=smoothstep(.486,.76,.52*cloud+.48*wind);
        sky=mix(sky,vec3(.8,.55,.432)+.23*pow(light,6.),.76*whisp);
        sky+=vec3(.23,.122,.022)*pow(light,11.);
        sky+=vec3(.22,.36,.28)*pow(light,44.)+vec3(.54,.48,.22)*pow(light,312.);
        sky+=vec3(.77,.72,.65)*(1.-smoothstep(.020,.0213,length(r-sun)));
    }
    vec3 c=sky;
    for(int j=0;j<3;j++) {
        float i=float(j);
        float h=ridge(x+7.,i)*(.1+.01*i)-.034-i*.084;
        h+=.014*sin(13.*x+i*.7)+.005*sin(38.*x+i*3.);
        float mid= .61*ridge(x+.03,i+2.7)+.39*f(vec3(13.*x,1.5*z,7.2+i));
        float d=h-z;
        float tex=f(vec3(x*28.+z*15.,z*11.,37.+i));
        float cliff=.82*mid+.28*tex+.10*smoothstep(.48,.7,tex);
        vec3 shade=mix(vec3(.265,.37,.425),vec3(.611,.61,.572),cliff);
        shade+= (tex-.52)*.15;
        vec3 mountain=mix(shade,horizon,clamp(.71-.155*i+d*.86,0.,.91));
        if (dusk==1) {
            mountain=mix(vec3(.242,.265,.341)+.098*cliff,horizon,clamp(.8-.172*i+d*.76,.19,.94));
            mountain+=.068*pow(light,6.);
        }
        c=mix(c,mountain,smoothstep(-.0018,.0018,d));
    }
    color=vec4(c,1.);
}
