import csv,json,hashlib
from pathlib import Path
from revision_common import *

def read(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def pct(x):return f'{100*float(x):.2f}%'
def pick(rows,**keys):return next(r for r in rows if all(str(r[k])==str(v) for k,v in keys.items()))
def main():
    controls=read('matched_controls.csv');ppv=read('consistent_ppv.csv');wx=read('wechat_exact_averages.csv');stability=read('stability_summary.csv');lat=read('latency_resident.csv');cascade=read('cascade_controls.csv')
    lines=['# 2026 年 12 月 22 日修订实验结果','',
        '本轮在独立目录完成计算修复、同数据公平对照、照片级外层验证、重复划分、级联路由和真实延迟。原始数据与历史结果保留。本轮新结果未用于宣称完成第二批独立微信验证。','',
        '## 核心结论','',
        'DiffCal 对特定传播处理造成的真图误报有明确缓解，但跨域排序退化仍在。接近 5% 误报的旧微信公平对照中，Raw 与 DiffCal 接近，固定半强度略高。级联的实际调用预算会随分布变化，必须同时报告误报、召回、调用率与实测延迟。','',
        '## 一致配置下的 PPV','',
        '以下固定 PE-bigG 排除 LAION 的同一映射与阈值，真图为 CF-WebP50，生成图为 WF-Chain，假定生成图占比 5%。这是明确条件分布的情景分析。','',
        '| solver 验证 | 方法 | 校准 | 真图误报 | 生成图检出 | PPV |','|---|---|---|---:|---:|---:|']
    for cv in ['historical','photo_grouped']:
        for name,kind in [('Raw','Pool'),('Raw','Grp'),('Half','Grp'),('DiffCal','Grp')]:
            r=pick(ppv,validation=cv,backbone='pebigg',excluded='laion5b',method=name,calibration=kind)
            lines.append(f"| {cv} | {name} | {kind} | {pct(r['fpr'])} | {pct(r['tpr'])} | {pct(r['ppv5'])} |")
    lines+=['','原稿 15.6%→69.8% 混用拟合配置，本轮修正值应按上表对应设置引用。分组 solver 版本还改变了校正模型，必须与仅修正统计量的历史 solver 版本分开。','',
        '## 旧微信上的相同平均误报比较','',
        '固定本批 99 张真图与 100 张生成图，对全部等概率校准子集计算精确平均。主表使用分组 solver，40 张校准取标准第 39 顺位。','',
        '| 方法 | 平均误报 | 平均检出 |','|---|---:|---:|']
    for name in ['Raw','Half','DiffCal']:
        r=pick(wx,validation='photo_grouped',method=name,n_platform=40,ascending_rank=39)
        lines.append(f"| {name} | {pct(r['expected_fpr'])} | {pct(r['expected_tpr'])} |")
    lines+=['','50 次抽样划分另存 wechat_paired_splits.csv，可能因有限抽样而均值不同。全部划分精确均值不能增加独立图像数量，也不能替代外部验证。','',
        '## 同数据的 Raw、Half 与 DiffCal 对照','',
        '以下为 PE-bigG、按原图分组 solver、Grp 校准和目标 alpha=5% 的冻结阈值结果。每格为实测误报率 / 检出率。局部 ROC 是单独的测试排序诊断。','',
        '| 套件 | 真图 / 生成图 | Raw | Half | DiffCal |','|---|---:|---:|---:|---:|']
    for suite in ['wildfake_chain','openfake_core','openfake_reddit','ai_vs_real','mllml_clean','mllml_chain']:
        rr=[pick(controls,validation='photo_grouped',backbone='pebigg',suite=suite,method=m,calibration='Grp',alpha=.05) for m in ['Raw','Half','DiffCal']]
        values=' | '.join(pct(r['fpr'])+' / '+pct(r['tpr']) for r in rr)
        lines.append(f"| {suite} | {rr[0]['n_real']} / {rr[0]['n_fake']} | {values} |")
    lines+=['','完整四格与半强度对照见 matched_controls.csv。DINOv3 探针、SigLIP2 文本方向和探针对照见 other_backbones_controls.csv，包含明确标记的固定 35 原型回退。探针方向使用生成图监督，校准仅使用真图。不能将探针整条流程称为零生成图训练。','',
        '## 整体拟合流程的外层原图验证','',
        '| 骨干 | 五折外层总体 R² |','|---|---:|']
    for r in read('nested_photo_validation.csv'):
        if r['source']=='all':lines.append(f"| {r['backbone']} | {float(r['r2']):.4f} |")
    lines+=['','每个外层折重新拟合协方差、原型和 solver，并剔除被验证的照片组。此指标是已知真图处理分布的泛化诊断，尚未验证向生成图或未知平台的迁移。','',
        '## 重复划分稳定性','',
        '| 骨干 | 方法 | 次数 | CF-Max 均值 | 第 95 百分位 | 超过 5% 的次数 |','|---|---|---:|---:|---:|---:|']
    for prefix in ['pebigg','pe']:
        for method in ['Raw','Half','DiffCal']:
            r=pick(stability,backbone=prefix,method=method,calibration='Grp',suite='CF-Max')
            above=round(float(r['fraction_above_5'])*int(r['n_trials']))
            lines.append(f"| {prefix} | {method} | {r['n_trials']} | {pct(r['mean'])} | {pct(r['p95'])} | {above} |")
    lines+=['','每次按原图重新拟合，Fold-B 在来源内部 iid 抽一个视图。重复使用已有图像，次数不会构成独立样本数。固定分层来源数量与测试分布的关系仍需明确，实测达标不自动扩展为任意新分布保证。','',
        '## 级联同协议比较','',
        '所有路由门限在 Fold-A 真图上固定，名义预算 20%，测试后不调参。以下为 11 个相关套件的非加权平均，套件之间可能共用图像，不能当作独立重复。','',
        '| 方法 | 路由 | 平均误报 | 平均检出 | 假定占比 5% 的调用率 |','|---|---|---:|---:|---:|']
    for method in ['Raw','Half','DiffCal']:
        for router in ['margin','random']:
            rs=[r for r in cascade if r['validation']=='photo_grouped' and r['method']==method and r['router']==router and r['nominal_budget']=='0.2']
            mean=lambda key:sum(float(r[key]) for r in rs)/len(rs)
            lines.append(f"| {method} | {router} | {pct(mean('fpr'))} | {pct(mean('tpr'))} | {pct(mean('call_pi5'))} |")
    lines+=['','不同方法的实际误报和调用率存在差别，本表不足以证明同风险、同预算下的召回优势。DiffCal 距阈值路由的更高召回同时伴随更高误报，需要在独立数据上预设并验证风险与成本约束。','',
        '## 本机真实端到端延迟','',
        'RTX 5060 Laptop GPU，FP16，单图五裁剪，两视觉塔驻留，80 张固定旧微信图含 76 真图与 4 生成图。计时从 JPEG 解码到路由与必要的模型推理、分数判断，不含模型加载。各图随机排列策略顺序，完成热身与缓存特征一致性检查。','',
        '| 策略 | 平均 ms | p50 ms | p95 ms | 实际 bigG 调用率 | 相对独立 bigG 平均加速 |','|---|---:|---:|---:|---:|---:|']
    base=float(pick(lat,strategy='bigG')['mean_ms'])
    for r in lat:
        lines.append(f"| {r['strategy']} | {float(r['mean_ms']):.1f} | {float(r['p50_ms']):.1f} | {float(r['p95_ms']):.1f} | {pct(r['call_rate'])} | {base/float(r['mean_ms']):.2f} 倍 |")
    lines+=['','本轮路由按新的 Fold-A 协议选择，与原稿硬编码门限不同，不能将本表直接当作原稿级联的逐项复现。名义 20% 在旧微信上变成 DiffCal 实际 51.25%，说明调用预算需要域外验证。随机路由在 80 张样本中的 27.5% 调用为该固定抽样的实现比例。每张仅一次计时，尚无多轮性能置信区间。','',
        '## 真伪处理响应','',
        '以下为完整 MLLMGenSet-Large 的 1000 张真图与 1000 张生成图，按照片配对比较传播前后绝对漂移，使用分组 solver。','',
        '| 类别 | Raw 平均绝对漂移 | DiffCal 平均绝对漂移 | 差值 95% 配对区间 |','|---|---:|---:|---|']
    for r in read('processing_response.csv'):
        if r['validation']=='photo_grouped' and r['content']=='All' and r['method']=='DiffCal':
            label='真图' if r['label']=='0' else '生成图'
            lines.append(f"| {label} | {float(r['mean_abs_raw']):.5f} | {float(r['mean_abs_corrected']):.5f} | [{float(r['ci_low']):+.5f}, {float(r['ci_high']):+.5f}] |")
    protocol=REV/'docs/独立微信验证协议.md';h=hashlib.sha256(protocol.read_bytes()).hexdigest()
    lines+=['','这些结果支持类别条件的处理响应不匹配，仍无法识别为特定语义机制。内容与编码计数见 content_codec_counts.csv，配对 bootstrap 区间未作多重比较校正。完整 2000 张包含此前微信审计使用的生成图，与此前排除这 100 张生成图的 1900 张诊断口径区分。','',
        '## 外部验证、论文与后续检查','',
        '用户已确认没有独立新批次，先冻结协议。协议提出 200 张目标校准真图、1000 张测试真图与1000 张测试生成图的采集方案，尚未采集。该配额是助手为尾部估计提出的选择。',
        '',f'冻结协议 SHA-256 为 `{h}`。','',
        '论文理论修订片段撤下精确参考抵消命题，保留轴向不变性、有界性与明确分布条件的保形结论。旧主文和补充 PDF 保留，尚未重建整篇稿件。原来的表格、图和摘要不能继续当作已修正版本使用。','',
        '每 30 分钟本地任务已经创建，检查主项目与对应 Git 仓库。新证据出现后先记录决策与交互，再执行合理实验。每次修改隔离追加，保护原数据。任务依赖本机与 Codex 的调度条件，直至用户要求暂停或取消。','',
        '未完成事项包括新实机批次、系统最新文献新颖性检索、独立风险和成本约束验证，以及整篇新 PDF。当前本机可复算步骤已执行并保存，后续自动任务不得将未完成项伪称完成。','',
        '## 可复算入口','',
        '依次运行 tests/test_metrics.py、src/run_revision.py、src/run_other_backbones.py、src/run_nested_validation.py、src/run_stability_revision.py、src/run_wechat_revision.py、src/run_cascade_revision.py、src/run_mechanism_revision.py 和 src/benchmark_cascade_revision.py，最后运行 src/build_revision_report.py。Python 3.13，BLAS 与 OpenMP 本轮均限制为 2 线程。神经网络计时还需要本机 PyTorch、open_clip、timm 和原权重。第三方包与权重未上传。','',
        '详细决策和相关交互见 docs/决策与交互记录.md，逐项实现见 docs/修改记录.md、changes.json 与 patches/。']
    report='\n'.join(lines)+'\n';(REV/'README.md').write_text(report,'utf8')
    (REV/'paper/修订主张.md').write_text('# 论文主张修订依据\n\n'+report,'utf8')
    writejson('frozen_protocol.json',dict(path='docs/独立微信验证协议.md',sha256=h,status='frozen_waiting_for_new_independent_data',user_confirmation='尚无新批次，先冻结协议'))
    print('Built report',len(report),'characters')

if __name__=='__main__':main()
