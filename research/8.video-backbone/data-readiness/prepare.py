"""Decode complete fixed SDSD subset into original R67 views; no model or flow."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[3]
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'research/4.temporal-consistency/scripts'))
from causal_reference_io_r75 import append,digest,write
import cv2
import numpy as np
from PIL import Image,ImageDraw


def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat()


def identity():
    f=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=os.getpid(),start_ticks=int(f[19]),state=f[0])


def verify():
    scope=json.loads((BASE/'process/preparation-source-freeze002.json').read_text())
    assert all(digest(ROOT/p)==h for p,h in scope['source_sha256'].items())
    return scope


def main():
    cv2.setNumThreads(1);os.nice(5)
    runtime=json.loads((BASE/'process/acquisition002/runtime.json').read_text())
    manifest=json.loads((BASE/'process/acquisition002/manifest.json').read_text())
    assert runtime['completed_normally'] and manifest['completed'] and manifest['member_count']==128
    plan_path=ROOT/'research/4.temporal-consistency/data/exploration-r67-sdsd/selection.json'
    plan=json.loads(plan_path.read_text());assert digest(plan_path)==manifest['selection_sha256']
    assert manifest['PNG_bytes']==plan['PNG_bytes'] and len(manifest['members'])==128
    index={r['member']:r for r in manifest['members']};assert len(index)==128
    assert set(index)=={r['name'] for r in plan['members']}
    out=BASE/'process/preparation002';out.mkdir(exist_ok=False)
    cache=ROOT/'.cache/datasets/SDSD/pilot-r67/prepared002'
    assert cache.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
    cache.mkdir(parents=True,exist_ok=False)
    figures=BASE/'report/preparation002';figures.mkdir(parents=True,exist_ok=False)
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify(),
        acquisition_manifest_sha256=digest(BASE/'process/acquisition002/manifest.json'),
        ROI_xyxy=[704,396,1216,684],fullFOV_AREA_wh=[480,270],contact_ordinals=[0,8,15],
        enhancement_CNN=0,flow=0,training=0,GPU=False))
    began,normal=time.perf_counter(),False
    decoded,views,contacts=0,[],[]
    try:
        for pair in plan['pairing_table']:
            scene=pair['scene'];values={'native_crop':{},'fullFOV_area':{}}
            for side in ['input','gt']:
                names=pair[side+'_names'];assert len(names)==16
                numbers=[int(Path(name).stem) for name in names]
                assert numbers==list(range(numbers[0],numbers[0]+16))
                native,resized=[],[]
                for ordinal,name in enumerate(names):
                    source=index[name];path=ROOT/source['path']
                    assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
                    assert path.stat().st_size==source['bytes'] and digest(path)==source['sha256']
                    with path.open('rb') as f:header=f.read(33)
                    assert header[:8]==b'\x89PNG\r\n\x1a\n' and header[12:16]==b'IHDR'
                    assert (int.from_bytes(header[16:20],'big'),int.from_bytes(header[20:24],'big'),header[24],header[25])==(1920,1080,8,2)
                    with Image.open(path) as image:
                        assert image.mode=='RGB' and image.size==(1920,1080)
                        array=np.asarray(image).copy()
                    assert array.dtype==np.uint8 and array.shape==(1080,1920,3)
                    native.append(array[396:684,704:1216].copy())
                    resized.append(cv2.resize(array,(480,270),interpolation=cv2.INTER_AREA))
                    decoded+=1
                    append(out/'sources.jsonl',dict(scene=scene,side=side,ordinal=ordinal,member=name,
                        path=source['path'],sha256=source['sha256'],shape=list(array.shape),dtype=str(array.dtype),
                        PNG_bit_depth=int(header[24]),PNG_color_type=int(header[25])))
                values['native_crop'][side]=np.stack(native)
                values['fullFOV_area'][side]=np.stack(resized)
            for view,arrays in values.items():
                h,w=(288,512) if view=='native_crop' else (270,480)
                assert arrays['input'].shape==arrays['gt'].shape==(16,h,w,3)
                path=cache/(scene+'-'+view+'.npz');np.savez(path,**arrays)
                row=dict(scene=scene,domain=pair['domain'],pair=pair['pair'],view=view,
                    path=str(path.relative_to(ROOT)),sha256=digest(path),bytes=path.stat().st_size,
                    input_shape=list(arrays['input'].shape),GT_shape=list(arrays['gt'].shape),dtype='uint8',
                    paired_by='Official independent sorting at same ordinal, not matching basename',
                    source_input_names=pair['input_names'],source_GT_names=pair['gt_names'])
                views.append(row);append(out/'views.jsonl',row)
            columns=[('native_crop','input'),('native_crop','gt'),('fullFOV_area','input'),('fullFOV_area','gt')]
            sheet=Image.new('RGB',(1024,1010),'white');draw=ImageDraw.Draw(sheet)
            draw.text((2,2),scene+' / fixed ordinal0,8,15 / input and reference; not enhancement or verified alignment',fill='black')
            for col,(view,side) in enumerate(columns):draw.text((col*256+2,18),view+' '+side,fill='black')
            for row,t in enumerate([0,8,15]):
                y=38+row*320;draw.text((2,y),f'ordinal{t}: full view above, unscaled center128 below',fill='black')
                for col,(view,side) in enumerate(columns):
                    array=values[view][side][t];h,w=array.shape[:2]
                    thumb=Image.fromarray(array);thumb.thumbnail((256,144),Image.Resampling.LANCZOS)
                    sheet.paste(thumb,(col*256,y+18))
                    sheet.paste(Image.fromarray(array[h//2-64:h//2+64,w//2-64:w//2+64]),(col*256+64,y+174))
            png=figures/(scene+'.png');pdf=figures/(scene+'.pdf')
            sheet.save(png);sheet.save(pdf,resolution=140)
            contacts.append(dict(scene=scene,PNG_path=str(png.relative_to(ROOT)),PNG_sha256=digest(png),
                                 PDF_path=str(pdf.relative_to(ROOT)),actually_viewed=False))
            print(dict(at=stamp(),scene=scene,decoded_members=decoded,prepared_views=len(views)),flush=True)
        assert decoded==128 and len(views)==8 and len(contacts)==4
        verify()
        write(out/'manifest.json',dict(at=stamp(),completed=True,source_members_decoded=128,
            original_sources=4,views=views,view_count=8,output_uint8_arrays=16,
            sensor_timestamps_independently_verified=False,alignment_independently_established=False,
            input_domain='Author ND-filter/high-ISO and repeated mechanical trajectory; not certified natural night dynamic GT',
            enhancement_CNN=0,flow=0,training=0,GPU=False,independent_final_opened=False))
        write(figures/'render-record.json',dict(at=stamp(),contacts=contacts,generated_only=True,
            actual_visual_review_pending=True,model_predictions=False,source_ordinals=[0,8,15]))
        normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,images_decoded=decoded,prepared_views=len(views),
            enhancement_CNN=0,flow=0,training=0,GPU=False))


if __name__=='__main__':main()
