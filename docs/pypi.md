# 发布带模型的 PyPI wheel

## 首次配置

在 [PyPI 项目发布设置](https://pypi.org/manage/project/deeptalk-asd/settings/publishing/) 添加 GitHub Trusted Publisher。Owner 填 `huyyxy`，Repository 填 `DeepTalk-ASD`，Workflow filename 填 `pypi.yml`，Environment 填 `pypi`。GitHub 的同名环境仅允许 `v*` 标签部署。发布任务通过 OIDC 获取短期凭据，无需保存 API Token。

## 发布

1. 更新 `pyproject.toml` 的版本和 Release Notes，提交并推送到 main。
2. 可先在 [PyPI 工作流](https://github.com/huyyxy/DeepTalk-ASD/actions/workflows/pypi.yml) 手动运行，下载并检查 wheel。手动运行始终跳过发布。
3. 为目标提交创建并推送与包版本完全一致的标签，例如版本为 `0.3.5` 时运行 `git tag v0.3.5 && git push origin v0.3.5`。普通分支推送不会触发该工作流。

构建任务从固定快照获取六个默认模型，校验 SHA-256，生成 wheel 并执行 Twine 检查、空缓存离线启动和源码测试。发布任务只上传已验证的 wheel。Pages 独立运行。若发布授权失败，可修复授权后重新运行失败任务。已上传的 PyPI 文件无法覆盖。

## 本地验证

在 Python 3.11 的干净虚拟环境中，从仓库根目录执行以下命令。请使用全新的输出目录，避免混入其他版本。

```bash
python -m pip install build twine pytest
out=$(mktemp -d)
python tools/build_wheel.py --outdir "$out"
python -m twine check --strict "$out"/*.whl
python -m pip install "$out"/*.whl
python -I tools/check_wheel.py
PYTHONPATH=src python -m pytest -q tests
```
