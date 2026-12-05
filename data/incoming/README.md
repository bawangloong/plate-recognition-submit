# 待导入的训练资源

把新找到的图放在这里。不要放冻结名单里的图（验证集、终测图）。

## chars

一个文件夹一个字，文件夹名用字本身，例如 `chars/京/`、`chars/使/`。
也可以用 `zh_jing` 这种已有目录名。

每张图只含一个字，背景留牌面颜色，不要带左右相邻的字。
png、jpg、jpeg、bmp、webp 都可以。

## scenes

整张场景或车牌近景放在 `scenes/`。
同目录放一个 `labels.csv`，表头：

```text
filename,number,color,x,y,w,h
green_01.jpg,沪AF22933,green,400,600,430,160
```

没有框时，x、y、w、h 留空。颜色用 blue、yellow、green、white、black。
