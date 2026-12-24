# 《别裁右边》三集 · 审片练习

[九集对照表](../../../movies/projects/AI短剧知识库/00-影视制作V2/10-红果前三集逐集拉片.md) · [选卡器](../../../movies/projects/AI短剧知识库/分镜选卡器.html) · [双端用法](../../docs/film-school-v2.md)

第一集沿用[第二轮 B 稿](../film-school-portrait-silent-offer.json)，只更换逐镜的对照问题。第二、三集接续原有提纲。按 24 fps 预排 1,728 帧，尚未生成视频。每张卡由全剧中的一集提炼，引用时只选与当前镜头有关的问题。比如第三集第一镜取的是《北往》饭桌留空的构图办法，场景改为母亲身旁的空座。

| 母稿 | 本集看什么 | 静音验收 |
|---|---|---|
| [第一集](ep01.json) | 白框遮挡与放开 | S04 能在 S05 说出身份前认出举相机的人吗？ |
| [第二集](ep02.json) | 受照顾的人看向照顾她的人 | S03 母亲看的是女儿还是手机？S05 谁还没答应？ |
| [第三集](ep03.json) | 从朝着画外的人到母女同框 | 对照 S01 与 S05，指出原来空的位置。 |

## 复跑

在仓库根目录执行。每次用新目录，保留上次的审片批注和原生计划。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
$run = 'runtime/portrait-series-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
foreach ($episode in 'ep01','ep02','ep03') {
    & $py -B -X utf8 scripts/check_film_lesson.py "examples/film-school-portrait-series/$episode.json" --out-dir "$run/$episode"
    if ($LASTEXITCODE) { throw "请核对 $episode 预检记录" }
}
```

逐集查 `validation.json`、`h3/S01.preflight.json`、`flow/board.html` 和 `review.json`。单镜的复核单留在本机。要试改拍法，另存母稿后修改原创动作、站位或景别。实拍道具照应有可用授权，母女、红围巾与举机反射需要在同一张底片中成立。
