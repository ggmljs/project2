# 数据与结果

- `datasets/` 下不放数据文件。Fashion-MNIST 的四个官方 IDX.gz 请自行放到 `datasets/fashion/`，
  详见 README 的「数据」一节。
- `results/member4/` 里的表格、图、预测与索引都是真实运行产物，已随仓库提交，可直接核对；
  重新运行脚本会覆盖同名文件（耗时会有正常波动，指标与数据指纹应一致）。

## 目录约定

```text
datasets/fashion/train-images-idx3-ubyte.gz
datasets/fashion/train-labels-idx1-ubyte.gz
datasets/fashion/t10k-images-idx3-ubyte.gz
datasets/fashion/t10k-labels-idx1-ubyte.gz
```
