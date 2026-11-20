# Study notes

- [DeepSeek V4 KV cache · vLLM 与 ATOM](dsv4-kv-cache/)：可交互讲义。← → 翻页，O 打开目录，R 切换阅读模式（附讲稿），页面底部的“源码”按钮可查看固定版本的源码片段。
- [DP Prefill 代价均衡 · DSV4-Pro DP attention](dsv4-dp-prefill-balance/)：按注意力代价削掉每步最慢那张卡的 prefill；代价模型、调度器实现、和会话迁移（spill）的对比、实验数据。
- [DeepSeek-V4.1-Flash 图解](dsv41-flash/)：V4.1-Flash 相对 V4 改了什么。概览、重点（CED、CSA2 跨层共享、分层 indexer、FP4 KV、SWA Bounded Replay）、对照论文图的精讲，附可交互的小演示。
- [ATOM 中的 MegaMoE 实现](atom-megamoe/)：从 MoE 计算讲起，分三部分：概览、重点（4 次 launch、fixed-slot 与 compact 两种 dispatch、实例选择、DP pad 行屏蔽、GEMM 融合）、代码精讲与优化记录。基于 ATOM da0e87d / aiter 2274275。
- [LMCache MP 模式的 RPC 开销 · MiniMax-M3 TP4](lmcache-mp-overheads/)：MP 模式为什么比进程内慢。原版 server 每次 RPC 的三笔开销（销毁导入的 IPC event 要等 GPU、每个 RPC 带整段 token 前缀、ObjectKey 逐个构造）的图解和举例，三项原型改动的端到端消融（原版、三项全开、inproc 各重复 3 次）和只压 server 的测试。基于 LMCache 0.5.6.dev139 / ATOM 6e9b3e1c5。
- [LMCache MP 最终优化：三项改动 · MiniMax-M3 TP4](lmcache-mp-final/)（[English](lmcache-mp-final/en.html)）：server 每个 RPC 的三处浪费和对应的三项改动（IPC event 复用、token hash 挪到 client、`--max-gpu-workers 4`；批量构造 ObjectKey 试过后未采用），配套的 mono 卡死修复，真实服务与只压 server 的逐项对比（sweep 到 512k），以及完整的复现步骤。中英文一键切换。基于 LMCache f22dec28 + yhl-amd/LMCache#2 / #3。
- [ATOM 外部 KV connector 设计 v2 · LMCache MP 解耦（ROCm/ATOM#3231）](atom-lmcache-external-connector/)（[English](atom-lmcache-external-connector/en.html)）：把 ATOM 内置的 lmcache_mp 拆成“ATOM 框架 + LMCache 后端”。两级入口（窄后端 / 完整 connector）、现状与目标架构图、启动与运行时的逐步对照、API 草案、线程与生命周期约定、落地步骤与验收。中英文一键切换。基于 ATOM 472ba87bc / LMCache dev 7e7e0f5c，草案。
