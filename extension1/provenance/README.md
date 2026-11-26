# 发布来源与核验范围

仓库内容来自第七轮认证源代码包。原始包与基线包、对应核验sidecar、最终验收记录作为 [Release 资产](https://github.com/Slowswingcloud/BUAA_DM_2026/releases/tag/extension1-v1.0.0)提供。

- 第七轮包 SHA256：`7bc7c787c0dfb914248feeec7bdce28d41f6ce4075887ab1c47b033f851bdcb9`。
- 默认管线原始干净恢复基线包 SHA256：`3ff2ad374a9deac4c2b84073fc5f71d80d31c64e69adcf737affdee8e9d12ca3`。

基线已在同一Python/GPU环境从无缓存、无任务模型状态恢复，并核对全部2035原始输入决策。第七轮验证默认代码和冻结证据与该基线相同，重新计算了包内完整对照指标、同32参考结果和五种融合权重；没有再次从头执行GPU特征提取。

上传时只修改了 `extension1/README.md` 和 `extension1/docs/submission-readiness.md` 的发布入口/最新指标说明，另新增仓库首页、字节保留属性和本目录；模型代码、实验数据与PDF未修改。完整快照及其中历史“未发布”记录保持原样，可从Release下载。源ZIP不含原始数据、权重、特征缓存、拟合模型或密钥。

`publication_manifest.json`核对包内552个文件及允许的两处文档更新。`.gitattributes`禁用自动换行转换，避免冻结证据的文件字节因平台变化而改变。源代码包相关核验命令按README放入相应下载资产后运行。
