# 数据处理任务归档

本目录用于按数据生命周期归档具身智能多模态数据处理方案，避免将“标注前清洗”和“标注后增强”混为同一处理阶段。

## 目录结构

```text
data-processing-archive/
├── pre-annotation-cleaning/
│   └── data-processing-flow.md
└── post-annotation-processing-and-augmentation/
    └── README.md
```

- `pre-annotation-cleaning/`：归档进入人工标注或自动标注之前的数据完整性、有效性、可用性、动作安全检查及标准化预处理流程。
- `post-annotation-processing-and-augmentation/`：预留给完成数据标注后的标签质检、样本筛选、数据均衡、数据增强及训练集构建任务。

## 归档原则

1. 每个处理阶段必须明确输入、输出、参数、失败语义和数据血缘。
2. 原始数据只读保存，清洗、裁剪、对齐和增强结果使用独立版本目录。
3. 所有派生数据必须能够追溯到原始 episode、源消息索引和执行配置。
4. 标注前处理不得生成未经确认的任务语义标签；标注后处理不得静默修改人工标签。
5. 算法逻辑发生变化时，应同步更新对应流程文档和算子说明。

