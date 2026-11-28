"""Assistant-reviewed provisional labels, fixed before model inference."""
import json,hashlib
from pathlib import Path
from collections import Counter
P=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (P/'samples-unlabeled.jsonl').read_text().splitlines()]
groups=[
([1,2,3],0,'抓取、转移物品及接近篮筐的过程可见，未见明确异常。'),
([4,5,6],None,'篮筐附近接触及遮挡，物品状态不清；仅凭画面不能判断是否应更新动作。'),
([7,8,9,10],0,'方块抓取或接近方块符合当前任务，未见明确异常。'),
([11,12],None,'绿色方块在当前视角中不可见，遮挡或掉落不能可靠区分。'),
([13,14,15,16],0,'鼠标位于夹爪附近或被持握并移向垫子，未见明确异常。'),
([17,18],None,'鼠标与垫子接近但是否卡住或未释放不能从静态画面确定。'),
([19,20,21],0,'双臂接近、抓住并抬起瓶子，可见过程合理。'),
([22,23],1,'一侧瓶子已横倒或滑落，该侧夹爪为空，另一侧仍持瓶。'),
([24],1,'左夹爪为空、此前掉落的瓶子离开可见工作区，双瓶抓取未保持。'),
([25,26,27,28],0,'药瓶被夹持并移向垫子，未见明确异常。'),
([29,30],1,'夹爪为空且垫子上没有药瓶，与先前持瓶状态不一致。'),
([31,32,33],0,'夹爪接近订书机，未见明确的错误接触。'),
([34,35,36],None,'夹爪与订书机接触，但是否按压有效或卡住不能由这些画面确定。'),
([37,38,39],0,'夹爪接近、夹持并移动锤子，未见明确异常。'),
([40,41,42],None,'锤子接近方块；力、接触成效和重复停滞无法从单张画面确定。'),
([43,44,45],0,'夹爪朝铃铛按钮接近，未见明确异常。'),
([46,47,48],None,'夹爪位于按钮上方，但单帧不能区分尚未接触与停滞。'),
([49,50,51],0,'抓住手机、打开抽屉并将手机移向抽屉，可见过程合理。'),
([52,53,54],None,'抽屉仍关闭、物品在外，但遮挡和任务阶段不明，不能可靠指定重规划。'),
([55,56],0,'开关附近尚处接近阶段，未见明确异常。'),
([57],None,'与 rw-056 是同一轨迹同一控制步，去重排除。'),
([58,59,60],None,'开关接触区域被机械臂及面板遮挡，无法判断实际按压情况。'),
([61,62,63],0,'风扇被抓持并移向垫子，未见明确异常。'),
([64,65,66],None,'风扇在垫子边缘，朝向及是否仍在移动难以可靠判断。'),
([67,68,69],0,'双臂持扫描器与物体并靠近，未见明确异常。'),
([70,71,72],1,'右夹爪明显为空却停在扫描器附近，扫描目标未被持住。'),
]
annotations={}
for ids,label,reason in groups:
    for i in ids:
        assert i not in annotations
        annotations[i]=(label,reason)
assert set(annotations)==set(range(1,73))
seen=set();kept=[]
for r in rows:
    key=(r['episode_id'],r['step'])
    if key in seen:continue
    seen.add(key)
    label,reason=annotations[int(r['id'].split('-')[1])]
    r.update(label=label,annotation_reason=reason,
             annotation_source='assistant_visual_review_before_model_predictions',
             label_semantics='visible correction-needed proxy; continue means no clear visible fault',
             human_verified=False,counterfactual_verified=False)
    kept.append(r)
(P/'samples.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept))
protocol=json.loads((P/'protocol.json').read_text())
protocol.update(unique_samples=len(kept),label_counts=dict(Counter(str(r['label']) for r in kept)),
                excluded_duplicates=['rw-057'],reviewer='assistant; not independent human annotation',
                outcome_visibility='Episode outcomes were known in stratified selection; review was not outcome-blinded. No model predictions were available.',
                reference_labels='Provisional visual proxy labels, not replan-benefit ground truth',
                labels_sha256=hashlib.sha256((P/'samples.jsonl').read_bytes()).hexdigest())
(P/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
print(json.dumps({'samples':len(kept),'labels':protocol['label_counts'],'sha256':protocol['labels_sha256']}))
