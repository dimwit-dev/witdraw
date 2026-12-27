# WitDraw: Core Design

This documents describes the core design of witdraw. For using witdraw, see the
[quickstart](quickstart.md).

## Overview

WitDraw is a probabilistic programming library for Scala 3 on top of DimWit. It uses 
named DimWit tensors to represent random variables and computations and context functions
to represent probabilistic programs.

A model is a Scala object consisting of the random variables (sites) and a generative
process (the probabilistic program) describing the joint distribution of all the variables. 
Different interpreters are used to interact with the model: The `ForwardSampler` produces
samples from the joint distribution and the `ModelScorer` computes the log-density for 
given fixed values. Manipulating a program, such as observing data, is done through simple program transformations.
For inference, `Latent` presents a program as a log-density over a single vector, which is what
algorithms such as NUTS work on.

Technically, every `Site ~ Distribution` in a probabilistic program creates a sample statement. Handlers
are simple program transformations, which can change or record these statements. The interpreter
finally decides which value each site gets.

Let's take as an example:
```scala
ForwardSampler.run(key):
   withTrace(observe(Y := y)(program))
```

The probabilistic program `program` contains sites, whose sample statements pass through the handlers to the interpreter. The `observe` handler fixes
the value of `Y` to `y` and `withTrace` records all sites. The program is finally interpreted by `ForwardSampler`, where it produces 
a sample from the program together with the recorded trace. Note that `observe` only fixes a value.
Drawing the other variables given this value is the job of inference.


#### Design principles:

- A model should represent the full joint distribution of its random variables. This joint distribution is then queried, conditioned and sampled from. 
- Models should be easy to compose from smaller models, which can be understood and 
  interrogated in isolation.
- The rank of values and their semantics should be visible from the types and not left implicit.
- The model must clearly convey the generative story using simple Scala code. 
- The system's core should be simple and easy to understand. More advanced and complicated operations, 
   such as advanced samplers, or complicated program transformations, should be independent of the core
   and never compromise the simplicity of the system. 
- Every transformation of a probabilistic program should result in an ordinary probabilistic program again.
   Hence, transformations can be combined freely and interpreters do not need to know about them.


## Probabilistic programs and Models

At the heart of WitDraw is the probabilistic program. It is modelled using Scala's
context functions. Here is an example:

```scala mdoc:invisible
import dimwit.*
import dimwit.stats.*
import witdraw.*
dimwit.initialize()
trait Sample derives Label
```

```scala mdoc 
def aProbabilisticProgram(x: Tensor0[Float32])(using ctx: ProbContext):
  (var1: Tensor0[Float32], var2: Tensor1[Sample, Int32]) = ???
```

The context `ctx` is the environment in which the probabilistic program is executed. Inside
the probabilistic program, the program calls out to `ctx.sample`, reporting
which `SampleStatement` are made. Once the program is run, the sample statements are
interpreted by the given context. To make the programs look more like math statements,
the syntax `Site ~ Distribution` is used to call `ctx.sample` for a given site and distribution.
A `Site` refers to an object that is used to identify a random variable. Each site lives within a
given scope. A scope is defined using a Scala object, which extends the `Model` trait.
We refer to a model as the object giving the scope, together with the set of sites declared within
that scope and the probabilistic program.

As an example, let's look at a simple regression model. The outcomes `y` depend
linearly on the inputs `x`, with an unknown slope and unknown noise `sigma`:

```scala mdoc
object Regression extends Model:
  object Slope extends Site[Tensor0[Float32]]
  object Sigma extends Site[Tensor0[Float32]]
  object Y extends Site[Tensor1[Sample, Float32]]

  def apply(x: Tensor1[Sample, Float32])(using ProbContext) =
    val slope = Slope ~ Normal(0f, 10f)
    val sigma = Sigma ~ HalfNormal(0f, 1f)
    val y = Y ~ Normal.isotropic(x *! slope, sigma)
    (slope = slope, sigma = sigma, y = y)
```

The sites declare the random variables together with their types. The `apply` method tells the
generative story: we first draw the slope and the noise, and then the outcomes given both.
The model is the object `Regression`. Applying it to the inputs, `Regression(x)`, gives us
the probabilistic program, which describes the joint distribution

$$p(\text{slope}, \sigma, y \mid x) = p(\text{slope}) \, p(\sigma) \, p(y \mid \text{slope}, \sigma, x)$$

## Sample statements

Each line `Site ~ Distribution` in a probabilistic program creates a `SampleStatement`, which is
passed to the context. It consists of four parts:

| Field | Meaning |
|---|---|
| `site` | The random variable |
| `distribution` | Its distribution, given the values drawn so far |
| `support` | The values the distribution can take, e.g. only positive ones |
| `value` | The value of the variable, if it has been fixed, e.g. by `observe` |

A sample statement also has a mathematical meaning: it is one factor of the joint density. The three
statements of `Regression` correspond exactly to the three factors in the formula above.

The context answers each statement with a value for the site, and the program continues with this
value. In our example, the distribution of `Y` can only be created once the values of `slope` and
`sigma` are known. The structure of a program is therefore only discovered by running it, and
the statements always arrive in the order in which they are written.

Sample statements are the only thing that is passed from a program to the handlers and the interpreter.
Hence, handlers and interpreters do not need to know anything about the model or about each other.
This is what keeps the core of the system simple.


## Handlers

Handlers are used to modify the behavior of a probabilistic program. They can intercept and change the sample statements, or add additional functionality such as tracing.
Examples are the `observe` handler, which sets the value of a site, the `intervene` handler, which corresponds to the do operator in causal inference, and the `withTrace` handler, which records the execution of the program. The `observe` handler manipulates the 
`SampleStatement` by setting its value, while `intervene` removes the statement and uses the given value instead. The `withTrace` in contrast, 
changes the program such that it returns the tracing result as an additional value. 

The result of applying a handler to a probabilistic program is therefore another, modified 
probabilistic program. 

## More sophisticated program transformations

Handlers transform the program by intercepting, changing and recording sample statements one
by one. They usually apply simple alterations to each statement before it reaches the interpreter.
It is, however, also possible to apply more complex transformations that need to run a program
several times, using an interplay of different handlers. An example is `marginalize`. The result is
again an ordinary probabilistic program, so handlers and interpreters do not need to know about it.

## Interpreters

The role of an interpreter is to give meaning to a probabilistic program. 
An interpreter defines what the sample statement does. 

### Forward interpreter 

The simplest interpreter is 
the `ForwardSampler`. Its `run` method takes a key and a probabilistic program, and runs the program with its own context. The `sample` method of this context takes a `SampleStatement`, containing among other things, the site, its distribution as well a potential observed value, as an argument, and 
returns a sampled value. This is how the sites in the probabilistic programs get the value. 

### Model scorer 

Another interpreter important interpreter is the `ModelScorer`. It takes a program, whose
values are all observed, and computes the log-density of the corresponding joint distribution.  



## Latent: Readying the program for inference

`Latent` is a class that brings a probabilistic program into a form that is ready for inference.
It traces through the program and discovers which sites are latent (i.e. unobserved).
It then maps each latent variable to unconstrained values, e.g. a positive variable to its logarithm, and flattens the structure, such that any inference algorithm sees all latent variables
as a single vector of real numbers. The `logDensity(params)` method is used to obtain
the log-density for the flattened parameters, corrected for the change of variables, and several
init variants let us initialize the variables. `result(params)` leads back from the vector to the
result of the model. Hence Latent provides a unified interface for inference over the latent structure.

All latent variables must be continuous. Discrete ones need to be summed out first, using marginalize.

## Inference

Thanks to the Latent abstraction, inference algorithms need to know nothing about models. 
They interact with the `Latent` object through its `logDensity` and `init` methods. 

As `logDensity` is by design differentiable, it is straight-forward to implement both 
gradient-based sampling methods as well as variational methods for any model.

## Packages

The separation between the core and the more advanced concepts is also reflected in the code. The package
`witdraw` contains only the core. All other packages build on it:

| Package | Content |
|---|---|
| `witdraw` | Programs, models, sites, handlers and interpreters |
| `witdraw.distributions` | Additional distributions |
| `witdraw.repeat` | Repeated parts of a model, `Plate` and `Markov` |
| `witdraw.marginal` | Summing out discrete variables |
| `witdraw.inference` | `Latent`, the inference algorithms and their diagnostics |

The core does not depend on any of the other packages. Inference does not need to know about repetition or
marginalization either, as it only ever sees an ordinary probabilistic program. A test
checks that these dependencies are respected.
