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
- 在”/compile/transform.py“文件中，由独立模块 WrapPrimitives 实现其功能。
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
- 1. SplitGraph 将图切分为线性和控制流
- 2. CompileGraph 将切分后的图转换为线性指令序列
- 3. OptimizeInstrs 进行指令优化，目前暂未实现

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
- 处理流程：
- 1. 只处理apply节点
- 2. apply节点且input不为常量，或者input为return，partial，switch，make_tuple之一，进行切分
- 3. 切分点集，保存到splits列表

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
- 指令集：

|函数        |条件                  |指令                                              |
|-----------|----------------------|-------------------------------------------------|
|push_graph|获取常量图的栈索引|add_instr('push_graph', node.value)|
|push|获取Node值的的栈索引|add_instr('push', node.value)|
|dup|确保节点值在堆栈顶|add_instr('dup', self.ref(node))|
|external|节点为Apply list|add_instr('external', run, args)|
|return_|节点为Apply且输入为常量|add_instr('return', self.ref(split.inputs[1]), self.height)|
|partial|节点为Apply且输入为常量|add_instr('partial', self.ref(split.inputs[1]), *tuple(split.inputs[2:]))|
|switch|节点为Apply且输入为常量|add_instr('switch', self.ref(split.inputs[1], inputs[2], inputs[3]))|
|make_tuple|节点为Apply且输入为常量|add_instr('tuple', *[self.ref(i) for i in split.inputs[1:]])|
|tailcall|节点为Apply且output，输入不是常量|add_instr('tailcall', self.ref(fn), self.height,len(split.inputs[1:]))|
|call|节点为Apply且输入不是常量|add_instr('call', self.ref(fn))|
|pad_stack|需要增加栈，插入到指令首位|instrs.insert(0, ('pad_stack', need_stack))|

- 处理流程：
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
- 相当于将指令集中常量图，替换为具体指令

### step_export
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
- 功能：生成可调用的指令集的运行环境

### step_wrap
```python
def step_wrap(self,
              graph,
              output,
              argspec,
              outspec,
              orig_argspec=None,
              orig_outspec=None,
              erase_class=False,
              erase_tuple=False):
        """Convert args to vm format, and output from vm format."""
```
- 功能: 调用运行程序，转换为源环境类型后输出

## nnvm compile静态分析
![静态图](image/myia-nnvm-flow.png)
- step_compile: 编译过程中，注册实际运行的环境，nnvm为NNVMConvertor，debug为debug_convert
- step_export: 输出过程中，初始化FinalVM 和 NNVMRunner
- step_wrap: 运行过程中，调用FinalVM的eval函数，和NNVMRunner的call运行过程

### NNVMConvertor 流程
功能: 将Myia Apply算子映射到nnvm对应的实现
流程:
- 1. 设置输入输出参数: input_names，input_types，output_specs
- 2. 创建nnvm图: nnvm.graph.create(sym.Group(list(self.eqv[o] for o in outputs)))
- 3. 生成编译环境: dg, lib, params = nnvm.compiler.build
- 4. 生成执行环境: module = graph_runtime.create(dg, lib, context)
- 5. 设置输入: module.set_input(n, p)
- 6. 关联运行模块: (NNVMRunner(module, self.input_names,input_types, output_specs, context),self.inputs, outputs)

### NNVMRunner 流程
- 初始化参数: input_names，input_types，output_specs，out
- 运行过程:
- 1. 设置输入: mod.set_input(**nnvm_args)
- 2. 执行操作: self.mod.run()
- 3. 获取输出: mod.get_output(out)

## nnvm compile动态分析
![静态图](image/myia-compile-execute-flow.png)
- 1. Pipeline编程过程，通过step_compile接口(1)，调用CompileGraph模块
- 2. CompileGraph模块运行时，通过注册的NNVMConvertor模块，调用convert方法(2)
- 3. NNVMConvertor完成资源和环境配置后，关联NNVMRunner并进行初始化(3)，完成指令编译(4)
- 4. Pipeline链接过程，通过step_link接口(5)，完成常量子图与指令的链接
- 5. Pipeline输出过程，通过step_export接口(6)，调用VMExport模块，并初始化FinalVM模块(7)，完成指令输出(8)
- 6. Pipeline运行过程，通过step_wrap接口(9)，调用FinalVM模块的eval方法(10)，运行指令
- 7. FinalVM模块的eval运行指令过程中，调用NNVMRunner的call方法(11)，完成每个算子运行，返回输出(12)完成整个运行流程

## 代码实例
```python
def f1(x, y):
    def f(xs, ys):
        return array_map(scalar_add, xs, ys)
    # return asscalar(array_reduce(scalar_add, f(x[:], y[:]), ()))
    return asscalar(array_reduce(scalar_add, f(x, y), ()))

@myia
def main(x, y):
    dfdx = grad(f1)(x, y)
    return dfdx
```

- 编译前Graph：
```
_parameter8 (4852717832) = {NoneType} None
_apply9 (4853043944) = {NoneType} None
_apply10 (4853045568) = {NoneType} None
_constant5 (4852372088) = {NoneType} None
_apply11 (4852558424) = {NoneType} None
_constant:1.0 (4852253752) = {NoneType} None
_constant:scalar_to_array (4852254032) = {NoneType} None
_constant:distribute (4852372872) = {NoneType} None
_constant:return (4852373880) = {NoneType} None
_parameter12 (4853046296) = {NoneType} None
__len__ = {int} 10
```

- 编译后指令
```
{'uinstrs': [
    ('pad_stack', 1), 
    ('external', <myia.compile.nnvm.NNVMRunner object at 0x1207689b0>, []), 
    ('return', -1, 3)
]}
```

## 对后端的述求
- 1. Myia在编译过程中，将Graph的条件、调用等分支进行切分后，转换为指令集，指令集中包换控制流；
- 2. Myia在指令运行时，通过VM实现控制指令的相关操作，相关指令有
  - call, tailcall, return, partial, switch, tuple, pad_stack, external 
- 3. Myia在指令运行时，external指令，会调用NNVMRunner实现算子运行。
- 述求：
  - 1. Myia输出图中，包含有控制流操作
  - 2. Myia控制流操作，需要GE支持
  - 3. 输出Myia依赖的nnvm算子列表
  - 4. 调试debug模式是否需要支持？

