- Q: when we write a pass on graph IR, whta's the benefits of Relay IR compared to nnvm graph IR?
- A: the type information is part of the AST. we support more flexible dtype and shape inferrence. we have explicit variable bindings which is good for code generation and scoping issues, we support abstraction(i.e. subgraphs/functions) we have support for control operators baked into the IR, we support recursion, can encode loops in the IR, and we support shape polymorphism/dynamic shapes in the IR. We also have a new AD algorithm(not yet merged) which can compute Nth order gradients over things like map, fold, etc.

- We also support for data types coming up allowing us to define networks over lists, trees, etc
- We also unified the attributed/parameters system from NNVM into TVM, we have well defined semantics for the entire IR in contrast to NNVM which had generic IR, and then semantics that were given to NNVM graphs by things like NNVM compiler/executor.
- The IR also supports inline constants which can be arbitrary tvm.nd.NDarray. 
Meaning we don't need specialized operators for scalar/non-scalar/generic case. 
For example we can just use Relay interpreter to do constant evaluation

# Relay IR
- 1. flexible dtype and shape inference
- 2. explicit variable binding
- 3. abstraction (i.e. subgraphs/functions)
- 4. control operators baked into the IR
- 5. we support recursion, can encode loops in the IR
- 6. shape polymorphism/dynamic shapes
- 7. Nth order gradients over things like map, fold, etc
- 8. data types coming up allowing us to define networks over lists, trees
- 9. inline constants

# Relay RFC
https://github.com/dmlc/tvm/issues/1673

# Relay Code
## python part 

