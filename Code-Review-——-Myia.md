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
指令集：
- ref: 获取Node值的的栈索引，
  - 如果是常量图，生成指令 add_instr('push_graph', node.value)
  - 其他情况，生成指令 add_instr('push', node.value)
- dup: 确保节点值在堆栈顶，生成指令 add_instr('dup', self.ref(node))
- external: 切分为Apply节点list，生成指令 add_instr('external', run, args)
- return_: 切分为Apply节点，若输入是常量，
  - 生成指令 add_instr('return', self.ref(split.inputs[1]), self.height)
- partial: 切分为Apply节点，若输入是常量，
  - 生成指令 add_instr('partial', self.ref(split.inputs[1]), *tuple(self.ref(inp) for inp in split.inputs[2:]))
- switch: 切分为Apply节点，若输入是常量，
  - 生成指令 add_instr('switch', self.ref(split.inputs[1]),self.ref(split.inputs[2]),self.ref(split.inputs[3]))
- make_tuple: 切分为Apply节点，若输入是常量，
  - 生成指令 add_instr('tuple', *[self.ref(i) for i in split.inputs[1:]])
- tailcall: 切分为Apply节点，若输入不是常量，且为graph.output，
  - 生成指令 add_instr('tailcall', self.ref(fn), self.height,len(split.inputs[1:]))
- call: 切分为Apply节点，若输入不是常量，且不为graph.output，
  - 生成指令 add_instr('call', self.ref(fn))
- pad_stack: push入栈，需要增加栈，插入到指令首位，
  - 生成指令 instrs.insert(0, ('pad_stack', need_stack))

处理流程：
- 将graph.parameter倒序后，进行压栈操作
- 切分后的graph（只包含apply节点），如果是list，建立运行资源和环境，获取 run, input, output
  - input，组装ref索引，生成args
  - run, 组装指令 add_instr('external', run, args)
  - output, push压栈
- 切换后的graph，如果是apply节点
  - 如果输入是常量，生成 return，partial，switch，tuple 指令 
  - 如果输入不是常量，节点是Graph输出，生成 tailcall 指令，其他则 生成 call 指令
- 如果需要增加栈，生成 pad_stack 指令，插入到首位，完成指令转换

### OptimizeInstrs
```python
class OptimizeInstrs(PipelineStep):
    """Run peephole optimizations.

    Inputs:         
        uinstrs: List of unlinked instructions

    Outputs:
        uinstrs: List of unlinked instructions
    """
```
暂未实现

### step_link
```python
step_link = LinkInstrs.partial()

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
- 依次遍历uinstrs指令序列，将push_graph指令，替换为push指令及mapping中对应参数

### step_export
生成可调用的指令集，并运行

```python
step_export = VMExporter.partial()

class VMExporter(PipelineStep):
    """Make a callable out of instructions.

    Inputs:
        instrs: instruction list

    Outputs:
        output: callable
    """

    def step(self, instrs):
        """Make a callable."""
        return {'output': FinalVM(instrs)}
```

## nnvm compile静态分析
![静态图](image/myia-nnvm-flow.png)
- step_wrap_primitives: Graph封装
