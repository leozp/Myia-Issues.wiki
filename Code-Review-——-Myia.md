# Pipeline 流程分析
在”/pipeline/standard.py“文件中，定义了具体操作流程。

## Pipeline定义
```python
standard_pipeline = PipelineDefinition(
    resources=standard_resources,
    steps=dict(
        parse=steps.step_parse,
        resolve=steps.step_resolve,
        infer=steps.step_infer,
        specialize=steps.step_specialize,
        erase_class=steps.step_erase_class,
        opt=steps.step_opt,
        erase_tuple=steps.step_erase_tuple,
        opt2=steps.step_opt2,
        cconv=steps.step_cconv,
        validate=steps.step_validate,
        wrap_primitives=step_wrap_primitives,
        compile=step_compile,
        link=step_link,
        export=step_export,
        wrap=steps.step_wrap,
    )
)
```

## Pipeline compile静态分析
![静态图](image/myia-compile-flow.png)
- step_wrap_primitives: Graph封装
- step_compile: 编译成指令集
- step_link: 链接子图
- step_export: 生成可调用VM
- step_wrap: 调用并封装为输出所需类型

## step_wrap_primitives
```python
    step_wrap_primitives = WrapPrimitives.partial()
    
    Inputs:
        graph: A graph

    Outputs:
        graph: The transformed graph
```
在”/compile/transform.py“文件中，由独立模块 WrapPrimitives 实现其功能。
- 功能：从处理过程上看类似于剪枝，将Graph中与结果计算无关的constant node进行封装，使其无法调用。
- 流程：遍历常量Node，将使用常量Node的Graph进行封装，并set_edge设置

## step_compile
```python
    step_compile = CompileGraphs.partial(linear_impl='nnvm', target='cpu', dev_id=0)

    Inputs:
        graph: A graph

    Outputs:
        mapping: map each graph to its starting position in the code list.
        uinstrs: list of unlinked instructions for all the graphs in
                 the cluster, starting with the passed-in graph.
```
功能：将Graph转换为指令集
流程：编译操作具体过程
- 1、SplitGraph 将图切分为线性和控制流
- 2、CompileGraph 将切分后的图转换为线性指令序列
- 3、OptimizeInstrs 进行指令优化，目前暂未实现

编译参数操作如下：
```python
    graph_transform = PipelineDefinition(
        resources=dict(
            lin_convert=nnvm_convert,
            target='cpu',
            dev_id=0,
        ),
        steps=dict(
            split=SplitGraph.partial(),
            compile=CompileGraph.partial(),
            optimize=OptimizeInstrs.partial(),
        )
    )
```
- 支持 debug 和 nnvm 两种模式
- nnvm 模式可选取 CPU 和 GPU

## nnvm compile静态分析
![静态图](image/myia-nnvm-flow.png)
- step_wrap_primitives: Graph封装

### SplitGraph
```python
class SplitGraph(PipelineStep):
    """Pipeline step to cut the graph into linear portions and control flow.

    Inputs:
        graph: A graph

    Outputs:
        splits: list of graph portions

    """
```
处理流程：
- 只处理apply节点
- apply节点且input不为常量，或者input为return，partial，switch，make_tuple之一，进行切分
- 切分点集，保存到splits列表

### CompileGraph
```python
class CompileGraph(PipelineStep):
    """Step to convert splits into linear instruction flow.

    Inputs:
        graph: A graph
        splits: list of graph portions

    Outputs:
        uinstrs: list of instructions for the graph (unlinked)

    """
```
处理流程：
- 只处理apply节点
- apply节点且input不为常量，或者input为return，partial，switch，make_tuple之一，进行切分
- 切分点集，保存到splits列表

### link
完成指令序列的链接

```python
    step_link = LinkInstrs.partial()
```

### LinkInstrs
```python
class LinkInstrs(PipelineStep):
    """Link unlinked instructions.

    Inputs:
        mapping: graph map
        uinstrs: unlinked instructions

    Outputs:
        instrs: linked instructions

    """

    def step(self, mapping, uinstrs):
        """Link instructions."""
        for i in range(len(uinstrs)):
            instr = uinstrs[i]
            if instr[0] == 'push_graph':
                uinstrs[i] = ('push', mapping[instr[1]])

        return {'instrs': uinstrs}
```
处理流程：
- 依次遍历uinstrs指令序列
- 若第一个指令为"push_graph"，则将随后一个指令替换为"push"及mapping中对应指令
- 遍历完成后实现指令链接

### export
生成可调用的指令集，并运行

```python
    step_export = VMExporter.partial()
```