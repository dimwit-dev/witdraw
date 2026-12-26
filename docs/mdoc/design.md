# witdraw: Core Design

How witdraw works internally: the ideas behind its core, how the pieces fit
together, and the decisions that shape them. For using witdraw, see the
[quickstart](quickstart.md).

## Overview

witdraw is a probabilistic programming library for Scala 3 on top of dimwit,
whose labelled tensors run on JAX. A model is ordinary Scala code that samples
named sites; everything else (forward sampling, conditioning, scoring,
inference) is a different way of running that same code.

The mental model in one paragraph: every `Site ~ distribution` in a model is a
call to a `ProbContext`. Handlers wrap the context to change or record those
calls, and an interpreter at the outside decides what each call returns.
`Latent` is the interpreter for inference: it traces the model once, lays the
latent sites out in a parameter vector (and the sites summed out in an
enumeration), and turns the model into a log-density over that space.
Inference algorithms only ever see that log-density and its parameters.

Design goals:

- **The model is the single source of truth.** Prior samples, posterior
  samples and the log-density all come from running the same model, so they
  cannot disagree. Posterior samples have the type of the model's own result.
- **Shapes and dtypes are checked at compile time** through dimwit's labelled
  axes, at sites as everywhere else.
- **Inference is gradient-based and compiled.** Continuous latent sites are
  mapped to unconstrained space; the model is traced and jit-compiled by JAX.
- **Small, composable pieces.** Each handler and interpreter is a few dozen
  lines; features come from composing them, not from special cases.

## Models as programs

A model is a `ProbProg[A] = ProbContext ?=> A`: a context function that, given
a `ProbContext`, runs and returns an `A`. The context has a single method,
`sample(statement): Tensor[T, V]`, and every `Site ~ dist` becomes one call to
it. The model never decides what a site's value is; the context does.

A model with inputs, e.g. data `x`, is a function of its inputs that returns
such a program: `regression(xData)` is the `ProbProg` for the data `xData`.

Two kinds of contexts exist:

| Kind | Role | Examples |
| --- | --- | --- |
| Interpreter | The outermost context. Decides each value and what a run produces. | `ForwardSampler` (draws free sites, returns the result), `ModelScorer` (requires every site observed, returns the log-density) |
| Handler | Wraps the context it is given. Sees each statement of its block, may change or record it, then passes it outward. | `observe` (sets `value`), `withTrace` (records), `ParamLayout.substitute` (sets latent values from parameters), `marginalize` (sums sites out, see below) |

In `ForwardSampler.run(key)(withTrace(observe(Y := y)(model)))` a sample call
travels from the model to `observe`, then `withTrace`, then `ForwardSampler`.
Statements flow outward. A handler can also `ask` the contexts outside it a
`Query`, whose answer flows back inward: whether a site is fixed further out
(`Fixed`, answered by `observe` and `substitute`), which transformations a plate
should apply to the code of each item (`ItemTransforms`, answered by
`marginalize` with `sumOut`), and a key for drawing
something that is not a site (`Randomness(site)`, answered by `ForwardSampler`
with a key folded from a key no site gets and the site's name, so asking is
read-only; `ModelScorer` answers that it does not draw). A
handler extends `Handler(outer)`, which passes on the questions it does not
answer; the interpreter answers the rest with the query's default. The core
defines only `ask` and the open trait `Query`; each query is defined next to
the code that uses it (`Fixed` in `Observe.scala`, `ItemTransforms` in
`Plate.scala`, `Randomness` in `Interpreters.scala`), so a new
transformation brings its own queries without changing the core.

`observe` is built on `intercept`, which changes the statements of the named
sites and checks that each is given once and sampled exactly once. A model
that samples a site twice is an error everywhere, because observing or
tracing it would be ambiguous.

## Sites, statements and supports

A site is a named random variable, declared as an object with the tensor type
of its values: `object Beta extends Site[Tensor1[Feature, Float32]]`.
Inside a model, `Site` is the model's own inner type: `Site[Tensor[T, V]]` is
its `ScopedSite[T, V]`, a `SiteDef[T, V]`, so shape and dtype are part of the
site's type. Sites are compared by identity; the name is for display and
comes from the object and its enclosing models.

`Beta ~ dist` builds a `SampleStatement` and passes it to the context. The
statement carries everything a handler or interpreter needs:

| Field | Meaning |
| --- | --- |
| `site` | Which site is sampled |
| `distribution` | Its distribution, for drawing and for `logProb` |
| `support` | The values the distribution can take |
| `value` | The site's value, if a handler fixed it: data from `observe`, or a value inference sets, e.g. through `substitute`. Interpreters use it instead of drawing, and score it. |

The support is found at compile time: `~` takes a `SupportOf[D, T, V]` for the
static type `D` of the distribution, e.g. `HalfNormal` gives
`GreaterThan(loc)`. When no instance is found the default is
`Support.Unknown`, which only fails if the site turns out to be latent.
Supports form an enum: the continuous ones (`Real`, `GreaterThan`, `Interval`,
`Simplex`, `Ordered`, `CorrelationMatrix`, `Rowwise`, `Custom`) and the
discrete ones (`Integers`, `Booleans`, `Discrete`, `Unknown`).

Each continuous support maps to a `Bijector[Z, X]` from unconstrained values to
the support: `forward`, `inverse` and `logDetJac`. For example,
`GreaterThan(0)` uses `exp`, with log-Jacobian `sum(z)`. Bijectors may change
the shape: a simplex along K is built from K - 1 coordinates. `Custom` brings
its own bijector, for supports witdraw does not know. Of the discrete supports,
`Integers` and `Booleans` list their values, so a scalar site with them can be
summed out.

## Traces

`withTrace(model)` is a handler that records every statement after the
handlers further in have changed it, together with the value the outer context
returned. It returns the model's result and a `Trace`: one `TraceEntry` per
site, in sampling order, holding the site, distribution, value, support and the
`fixed` flag. Which sites are latent depends on the
handlers inside the trace: around `substitute(p)(model)` no site is.

Traces are how witdraw learns the structure of a model without any static
analysis: run it once, look at what happened. Put `withTrace` outside
`observe`, so it sees which sites are fixed. A `Trace` is also a
`SiteValues`, so `trace(Sigma)` reads a site's value with its static type.

## Latent: the inference interpreter

`Latent` turns a conditioned model into something inference can move in: a
vector `p` along `LatentDim`, laid out by a `ParamLayout`, one slot per latent
site with its offset, size and bijector. `layout.substitute(p)` is an ordinary
handler that sets every latent site to its value at `p` and sums the
log-Jacobians; the private `at(p)` puts it around the model, and every other
operation of `Latent` is built on it. Sites summed out with `marginalize` are
not latent sites: the model itself sums them out, so `Latent` never sees them.

```mermaid
flowchart TD
    D["<b>Latent.discover</b><br/>traces one forward run of the model"]
    L["<b>ParamLayout: latent sites</b><br/>a vector p along LatentDim<br/>one slot per site: offset, size, bijector"]
    A["<b>at(p): every latent site set</b><br/>substitute(p) around the model,<br/>which sums log |det J|"]
    S["<b>ModelScorer: densities</b><br/>logDensity, modelLogDensity"]
    F["<b>ForwardSampler: results</b><br/>result(p), jit-compiled once, for all draws"]
    D --> L
    L --> A
    A --> S
    A --> F
```

`Latent.discover(model)` builds the layout from one forward run:

1. Trace the model with a fixed key. Unobserved sites are latent.
2. Reject latent sites that are not `Float32`: they must be observed or summed
   out.
3. Build the `ParamLayout`: per latent site a `Slot` with its offset and size
   in the vector, its traced value, and the flatten and unflatten functions of
   its bijector's unconstrained value.

The bijector is looked up anew in every run, from the support of that run's
statement. A support may therefore depend on other sites, e.g.
`X ~ Uniform(0, sigma)`. The layout only fixes sizes and offsets, which must
not depend on values.

`Params` is an opaque `Tensor1[LatentDim, Float32]`, path-dependent on its
latent. Inference moves in it; users read results instead. `Result` is the
model's own return type, carried as a type member so that `latent.result(p)`
and `chain.samples` are typed like a forward run.

## Scoring and reading results

Every quantity `Latent` offers is one interpreter run over `at(p)`:

| Operation | How it is computed |
| --- | --- |
| `modelLogDensity(p)` | `ModelScorer.runWithResult(at(p))`: the model's log-density. Its maximum is the posterior mode, independent of the bijectors (MAP uses it). |
| `logDensity(p)` | The same plus the log-Jacobian: the density of the unconstrained values (NUTS and Laplace use it) |
| `result(p, key)` | `ForwardSampler.run(key)(at(p))`, jit-compiled once, for all draws. The key draws only the sites summed out; `result(p)` uses a fixed one |
| `partOf(site)(v)` (internal) | The entries of a site in any vector over the parameters, e.g. a gradient or a mass matrix: the slot's part, without a bijector |

Starting values: `init` packs the traced values; `initWith(Sigma := …)` traces
the model at the given values to get the supports there, then packs, and
rejects values outside their support; `initRandom` draws every unconstrained
coordinate uniformly in `[-radius, radius]`, as Stan does.

## Marginalization: a program transformation

Gradient-based inference cannot move in discrete sites, so witdraw sums them
out: `marginalize(SwitchPoint)(model)` is the model with the marginal
distribution `p(θ, x) = Σ_z p(θ, z, x)`, and `Latent`, NUTS, MAP and Laplace
work on it unchanged. The summing is done by `sumOut(z)(block)`, a handler
that owns its block, so it can run the block more than once:

1. The sites before `z` do not depend on it: they are sent out as they are.
   Then `z`'s values are read from its support, given those sites.
2. The block runs once for every value of `z`, vectorised: one branch per
   value, each with a log-weight `log p(z = k) + log p(earlier sites | z = k)`.
3. Every other site is sent out once, as an ordinary site, whose distribution
   is its distribution given the sites before it, with `z` summed out: the
   mixture `Σ_k w_k p(s | z = k, earlier)`, with weights from the log-weights.
   It samples by choosing a branch, and scores by `logsumexp`. By the chain
   rule, these distributions multiply to the marginal.
4. The block's result is computed once more, with `z` drawn from its exact
   posterior given all other sites, `p(z | θ, x)`. So the samples of a chain
   hold draws of the joint posterior,
   `p(θ, z | x) = p(θ | x) p(z | θ, x)`.

Each site sent out runs the block again, as a plate does; under jit this is
compile time only. The draw of `z` uses the interpreter's key, asked with
`Randomness(z)`: for `latent.result(p, key)`, that of `ForwardSampler.run(key)`.
When the run does not draw, e.g. under `ModelScorer`, `z` is set to its most
probable value instead.
A chain keeps a key for its results, and `chain.samples` splits it into a key
per draw. In a plate, each item answers `Randomness` with the key outside
folded with its index, so the items draw independently.

A site of a plate is summed out in every item: the plate asks the contexts
outside with `ItemTransforms` which transformations to wrap around the code of
each item, and `marginalize` answers with `sumOut` of its sites in that plate.
So the plate knows nothing about marginalization; any transformation that acts
per item can use the same query. The items are independent, so N items with K values each cost K
runs, not K^N. The value summed out must stay in its item.

Summed-out sites stay conditionable from outside: before summing, `sumOut`
asks `Fixed(z)`, and when a handler outside fixes `z`, e.g. an
`observe(Z := z)` around `marginalize(Z)(model)`, the block runs as it is and
`z` is observed. An observation inside the block contradicts summing it out,
and is an error.

Limits: a site summed out must have finitely many values that do not depend
on other sites (`DiscreteUniform` with fixed bounds, `Categorical`,
`Bernoulli`), and outside plates it must be scalar. Under jit, every value is
traced, also fixed bounds such as those of `DiscreteUniform(0, 3)`, so the
run that reads the values evaluates whatever depends on no traced value at
once (JAX's `ensure_compile_time_eval`): fixed bounds are numbers there, and
bounds that depend on other sites stay traced and are an error. Several sites are summed out one inside
the other, so the cost of each density evaluation grows with the product of
their sizes.

## Inference

Inference algorithms know nothing about models. They see a `Latent` only
through `Params`, `logDensity`, `modelLogDensity`, the `init` methods and a
cache, or they take any log-density over any `TensorTree` position.

| Algorithm | Uses | Mechanism |
| --- | --- | --- |
| `NUTS` | `logDensity` | BlackJAX NUTS; `NUTS.adapt` runs Stan's window adaptation of step size and inverse mass matrix (diagonal or dense) |
| `MAP` | `modelLogDensity` | Adam ascent in unconstrained space, so the mode stays inside the supports and does not depend on the bijectors |
| `Laplace` | `logDensity` | The mode, then a Gaussian with the inverse of the negative Hessian as covariance, in unconstrained space |

All share `SamplingAlgorithm`: an `init` from a position to a state and a
`step` from a key and state to the next state and an info. `sample` runs
`numDraws` steps in one compiled `scan`, so `step` must be traceable; `iterate`
steps one at a time. The compiled kernel is kept with the latent, under a
typed `CacheKey`, so further chains of the same latent reuse it; it lives as
long as the latent, whose log-density it refers to.

A `Chain[P, I]` holds `(position, info)` pairs. `chain.samples` maps each
position to the model's result through a `ModelResult[P, A]` given: for
`latent.Params` it is `latent.result`. What the model still draws there, the
sites summed out, it draws with a key per draw, split from a key the chain
keeps, so the same chain gives the same samples. Many draws are a `Seq` of the model's results, of any type;
`ForwardSampler.sample` computes them in one vectorised run and splits the
result, so its model's result needs a `TensorTree`. A quantity over all draws
is stacked with `stacked`, along the axis `Draw`, e.g.
`chain.samples.map(_.beta).stacked`; a `Seq` of named tuples of tensors is
stacked field by field, e.g. `chain.samples.stacked.beta`; `Diagnostics` takes such stacked draws,
one tensor per chain. Several chains are a `Seq[Chain]`; running each in a
`Future` makes them run in parallel on the CPU. `Diagnostics` gives R-hat and
ESS per site.

## Models and site naming

A model is an object that extends `Model`: it holds its random variables, its
sites, and samples them in its `apply`, the joint distribution of its sites
given its inputs:

```scala
object regression extends Model:
  object Alpha extends Site[Tensor0[Float32]]
  object Y extends Site[Tensor1[Sample, Float32]]

  def apply(x: Tensor2[Sample, Feature, Float32])(using ProbContext) = ...

observe(regression.Y := yData)(regression(xData))
```

`regression(xData)` is the program, a `ProbProg`. Outside the object, sites
are written with the model's name, `regression.Y`: the variables belong to the
model. Parts of a model's code, e.g. a prior and a likelihood, go in the same
object, and other uses than the joint distribution get named methods. A model
has a descriptive lowercase name, e.g. `regression` or `globeTossing`.

A larger model is built from models. A model used more than once is a trait
that extends `Part`, and each object extending it and `Model` is one instance
with its own sites: an object that is a model always extends `Model`.
`object mean extends Linear, Model` inside
`object bloodPressure extends Outcome, Model` inside
`object locationScale extends Model` gives the site
`locationScale.bloodPressure.mean.Intercept`. Any model can become a part of a
larger one unchanged.

The mechanism is the `Scope`. At runtime, every `SiteDef` and `Model` takes the
enclosing scope as a `using` parameter, for its name: a model provides itself
as the scope for its body, and `Scope.Root` is the default outside all models.
At compile time, sites and models are declared with the inner traits of their
scope, `Site` and `Model`, so their types know the scope: a site's type seen
from outside, `All`, the type `:=` takes, is its declared type with the
scope's `Prefix` in front: the axes of the plates around it. A `Part` leaves
its prefix open, and the `Model` an instance extends, that of the place it is
declared in, fixes it, so the same part has the right types inside and outside
plates. `Part` declares a member that only `Model` implements, so an instance
that forgets `Model` does not compile.

Plates and Markov chains follow the same rule, so `Scope` knows nothing about
them: `object point extends Plate[Data], Model`. `Plate[L]` and `Markov[L]`
are `RepeatedScope[L]`s, defined outside `Scope`, which say what the object
is; `Model` says where it is. `Model`'s `Prefix` is the enclosing scope's
with the axes the model adds, `Scope.AxesOf[this.type]`: `L` for a repeated
scope, none otherwise. `AxesOf` matches `Part` first, so an instance that is
not an object, e.g. `new Linear with Model`, whose type does not rule out
being repeated, still reduces; a final member that `Part` and
`RepeatedScope` define differently keeps anything from being both. So a plate,
too, can be written once as a trait and declared in several places. Since sites are compared by identity, two instances of
the same model never share a site, and the path only matters for display and
errors.

A model can return a typed record of its values (e.g. a `case class Values`)
alongside its output. Such records are tensor trees, so they appear in the
result of the larger model and therefore in every prior and posterior sample.

## Design decisions and constraints

| Decision | Why | Consequence |
| --- | --- | --- |
| Models are traced, never run eagerly by inference | NUTS, MAP and Laplace all trace the log-density (jit, grad, scan) | A model may not read a latent-dependent value with `.item`; branches on latent values use `where`. dimwit reports the error directly. Control flow on data is fine. |
| Structure is learned from one forward run | No static analysis of Scala code | Which sites are latent, their shapes and the sizes in the layout must not depend on drawn values |
| Bijectors are built per run, from the statement's support | Supports may depend on other sites | The layout fixes only offsets and sizes |
| `marginalize` is a program transformation, `sumOut` | Inference needs to know nothing about summing out; it composes with plates, per item | A site summed out stays conditionable through the `Fixed` query; its draws come back in the model's result, not as parameters |
| Posterior samples are model results | Prior and posterior read the same way, typed | `result` needs the model to return a `TensorTree` |
| Many draws are a `Seq` of model results; `stacked` stacks a quantity along `Draw` | One rule for any result type, domain objects included; reductions over draws are tensor operations after `stacked` | Stacking is explicit, `samples.map(_.beta).stacked`; `ForwardSampler.sample` runs vectorised, so its model must be traceable |

File map of `core/src/main/scala/witdraw`:

| File | Contents |
| --- | --- |
| `ProbContext.scala` | `ProbProg`, `ProbContext`, `Handler`, `Query`, `SampleStatement` |
| `Site.scala` | `Site`, `SiteDef`, `~`, `Observation`, `SiteValues`, `ModelResult` |
| `Scope.scala` | `Scope` with its inner `Site`, `ScopedSite` (`:=`) and `Model`, which places a model; `Scope.Root`; `AxesOf` |
| `Model.scala` | The top-level `Model`, `Part` and `ModelBase`: what a model is |
| `Markov.scala` | `Markov`, `StepContext`, `NextContext`, `chain`, `prev`: a model repeated step after step, each step seeing the one before |
| `Interpreters.scala` | `ForwardSampler`, `ModelScorer`, the query `Randomness` |
| `Observe.scala` | `observe`, the shared `intercept`, the query `Fixed` |
| `Marginalize.scala` | `marginalize` |
| `SumOut.scala` | `sumOut`: a site summed out by running its block for every value |
| `DiscreteValues.scala` | The values of a discrete site, listed from its support at compile time, for summing it out |
| `Plate.scala` | `Plate`, `ItemContext`, `repeat`, `repeatOver`: a model repeated per item; the query `ItemTransforms` |
| `SiteBySite.scala` | The runner plates, chains and `sumOut` share: code run for several entries, its sites sent out one at a time; `EntryRun`, the handling of the sites in one run, wrapped by each runner in the context it promises; `Vmapped`, running all entries at once (plates, `sumOut`) |
| `RepeatedScope.scala` | What plates and Markov chains share: an axis, the check that a site is declared inside, the `Stacked` runner base |
| `Trace.scala` | `TraceEntry`, `Trace`, `withTrace` |
| `Support.scala` | `Support`, `SupportOf`, support to bijector |
| `Bijector.scala` | `Bijector`, `BijectorTo`, the standard bijectors |
| `ParamLayout.scala` | The continuous latent space: slots, `substitute`, starting values |
| `Latent.scala` | The inference interpreter: `discover`, densities, results |
| `inference/` | `SamplingAlgorithm`, `Chain`, `NUTS`, `MAP`, `Laplace`, `Diagnostics` |
| `distributions/` | `Half`, `Inverse`, `Ordered`, LKJ and other distributions beyond dimwit's |
