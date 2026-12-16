"""Assemble time-stamped excerpts of independent simulated trials at 50 Hz."""
import argparse,json,subprocess as sp,tempfile
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from .movie import face
F=50
W,H=1920,1080
# Each source interval is measured in presentation time. Source files 57
# and 60 already carry an explicit 0.5x playback label and time axis.
clips=[
 ('54_ascent',0,5.40,'intro','西西弗斯','G1    /    直径 1.44 米的自由球    /    多组仿真选段'),
 ('54_ascent',5.40,11.70,'01','左右手怎样交替承担推力？','30 kg     12° → 17°     500 Hz 全身反馈'),
 ('57_contact',6.9,15.2,'','掌垫压力',''),
 ('54_ascent',15.40,23.60,'02','深前倾，让胸部接力','胸垫开始承重，双臂卸载'),
 ('60_balance',10.3,18.1,'','压力中心',''),
 ('53_sensors',11.8,20.4,'','轻重分流',''),
 ('62_orbit',10.40,19.60,'03','转过身去，用背顶','单独的 12° 坡    /    30 kg    /    全身反馈'),
 ('55_turn30',19.60,24.20,'','肩背交接',''),
 ('62_orbit',24.20,29.40,'04','肩部把推力交给上背','同一次仿真，球和机器人都没有重置'),
 ('62_orbit',34.10,41.30,'05','背向上坡，倒着蹬地','球心沿坡净前进 3.17 米'),
 ('61_direct',15.40,23.00,'','残差强化学习接力',''),
 ('63_sharp',63.80,78.40,'','18° 越顶',''),
 ('54_ascent',76.50,82.50,'end','站稳，松手','回到开场的 17° 试验    /    球心累计升高 2.31 米'),
]
def overlay(entry):
    tag,title,sub=entry[3:]
    big=tag=='intro'
    w,h=(1250,510) if big else (1170,390)
    y,x=np.ogrid[:h,:w]
    alpha=np.clip((1.-(x/w)**1.85)*(1.-(y/h)**1.6),0.,1.)
    a=np.empty((h,w,4),dtype=np.uint8);a[:,:,:3]=[7,18,26]
    a[:,:,3]=np.rint(205*alpha)
    layer=Image.fromarray(a)
    d=ImageDraw.Draw(layer)
    left=70;gold='#ffc96b'
    d.line((left,68,left+48,68),gold,4)
    cap='S I S Y P H U S     /     M U J O C O' if big else ('S I S Y P H U S      /      F I N A L E' if tag=='end' else 'S I S Y P H U S      /      '+tag)
    d.text((left+66,68),cap,font=face(24,True),anchor='lm',fill=gold)
    def line(t,cy,size,bold):
        f=face(size,bold,True)
        assert d.textlength(t,font=f)<w-180,t
        d.text((left,cy),t,font=f,fill='#fffef8',anchor='lm',stroke_width=1,stroke_fill='#404244')
    line(title,158 if big else 138,96 if big else 52,True)
    line(sub,260 if big else 207,32 if big else 29,False)
    return layer
def probe(p):
    obj=sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,duration,nb_frames','-of','json',str(p)])
    return json.loads(obj)['streams'][0]
def render(base,out,cpu=False):
    timeline=[];clock=0
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        folder=Path(td)
        for i,c in enumerate(clips):
            src=base/(c[0]+'.mp4')
            start,end=c[1:3]
            assert end>start and all(abs(t*F-round(t*F))<1.e-6 for t in (start,end))
            n=round((end-start)*F)
            info=probe(src)
            assert info['avg_frame_rate']=='50/1' and int(info['nb_frames'])>=round(end*F)
            timeline.append(dict(at=clock/F,source=c[0],from_s=start,to_s=end,frames=n,title=c[4]))
            print(i,clock/F,c[0],n,flush=True)
            name=folder/f'{i:02d}.mp4'
            cmd=['ffmpeg','-nostdin','-y','-loglevel','error','-threads','4','-ss',str(start),'-i',str(src)]
            graph='[0:v]scale=1920:1080:flags=lanczos:in_color_matrix=bt709:out_color_matrix=bt709,format=yuv420p,setsar=1'
            if c[3]:
                png=folder/f'title{i:02d}.png'
                overlay(c).save(png)
                cmd+=['-i',str(png)]
                graph+='[bg];[1:v]format=yuva420p[txt];[bg][txt]overlay=0:0:repeatlast=1'
            if i==len(clips)-1:graph+=',fade=t=out:s='+str(n-42)+':n=42'
            cmd+=['-filter_complex_threads','3','-filter_complex',graph+'[v]','-map','[v]','-an','-frames:v',str(n),
                  '-r','50','-video_track_timescale','50000','-pix_fmt','yuv420p','-colorspace','bt709',
                  '-color_primaries','bt709','-color_trc','bt709']
            cmd+=(['-c:v','libx264','-preset','fast','-crf','16'] if cpu else
                  ['-c:v','h264_nvenc','-preset','p6','-rc','vbr','-cq','15','-b:v','0'])
            sp.run(cmd+[str(name)],check=True)
            assert int(probe(name)['nb_frames'])==n
            clock+=n
        manifest=folder/'cuts.txt'
        manifest.write_text(''.join(f"file '{i:02d}.mp4'\n" for i in range(len(clips))),encoding='ascii')
        sp.run(['ffmpeg','-nostdin','-y','-loglevel','error','-f','concat','-safe','1','-i',str(manifest),
                '-c','copy','-movflags','+faststart',str(out)],check=True)
    info=probe(out)
    assert int(info['nb_frames'])==clock and abs(float(info['duration'])-clock/F)<1.e-4,info
    assert info['avg_frame_rate']=='50/1'
    out.with_suffix('.json').write_text(json.dumps(timeline,ensure_ascii=False,indent=2),encoding='utf8')
    print('OK',info)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--cpu',action='store_true')
    a=parser.parse_args()
    render(a.base,a.out,a.cpu)
