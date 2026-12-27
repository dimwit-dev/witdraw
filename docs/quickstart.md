# Quickstart: Bayesian linear regression

In WitDraw, a model is a joint probability distribution over all quantities
of a problem. This includes the parameters we want to learn as well as the data we observe, all modeled as random variables.  Once the joint distribution is written down, the model is used for generating samples, evaluating its density and, above all,
conditioning it on the data we have observed. This guide develops these ideas
on the classical example of Bayesian linear regression.

## Modelling the joint distribution

We want to model outcomes $y_n$ as a linear function of features $x_n$, plus
Gaussian noise. The joint distribution can be written down as follows:

$$
\begin{aligned}
\alpha &\sim \mathcal{N}(0, 10^2) && \text{intercept} \\
\beta  &\sim \mathcal{N}(0, 10^2 I) && \text{weights, one per feature} \\
\sigma &\sim \text{HalfCauchy}(0, 5) && \text{noise scale} \\
y_n &\sim \mathcal{N}(\alpha + x_n \cdot \beta,\ \sigma^2) && n = 1, \dots, N
\end{aligned}
$$

Given the features $x = (x_1, \dots, x_N)$, these four lines define the joint distribution over all random variables of
the problem:

$$
p(\alpha, \beta, \sigma, y \mid x)
  = p(\alpha)\, p(\beta)\, p(\sigma) \prod_{n=1}^N p(y_n \mid \alpha, \beta, \sigma, x_n).
$$

Each line contributes the distribution of its variable given the variables it
depends on. The first three lines define the prior distributions. They do not depend on the data. The last line describes how the outcomes $y_n$ depend on the parameters and the features. There is one factor $p(y_n \mid \alpha, \beta, \sigma, x_n)$
per observation. Note that the model does not describe how the features arise: they are
fixed inputs, which is why they appear only to the right of the bar, as variables we condition on.

The same factorisation can be read as a recipe for generating data: draw
$\alpha$, $\beta$ and $\sigma$ from their priors, then each $y_n$ given the values drawn for them.
This is why such a model is called a *generative* model.

Most of this guide consists of asking questions of this one joint distribution.
The two most basic questions are: what do draws from it look like, and what is its density at a given point, that is, when every variable, parameters and outcomes alike, is assigned a value?

Let's see how to answer these questions in WitDraw. 

## Setup

We import [dimwit](https://github.com/dimwit-dev/dimwit), which provides the
tensors and distributions, and WitDraw itself:

```scala
import dimwit.*
import dimwit.stats.*
import witdraw.*
import witdraw.inference.{Latent, NUTS}
import witdraw.inference.Summary.summary
```

Every program that uses dimwit must initialise the dimwit runtime first:

```scala
dimwit.initialize()
```


## Writing the model

A model in WitDraw is an object that extends `Model`. Its random
variables are declared as `Site` objects, parametrized over the tensor type
they represent. The `apply` defines the generative process. It takes as parameters 
all the unmodelled data it depends on as well as a `ProbContext`. 
The `ProbContext` is a context that is provided later on to
interpret the model when it is run.

```scala
trait Feature derives Label 
trait Sample derives Label

object regression extends Model:
  object Alpha extends Site[Tensor0[Float32]]         // intercept
  object Beta extends Site[Tensor1[Feature, Float32]] // regression weights
  object Sigma extends Site[Tensor0[Float32]]         // noise scale (> 0)
  object Y extends Site[Tensor1[Sample, Float32]]     // outcomes

  def apply(x: Tensor2[Sample, Feature, Float32])(using ProbContext) =
    val alpha = Alpha ~ Normal(0f, 10f)
    val beta = Beta ~ Normal.isotropic(
      Tensor1(x.extent(Axis[Feature])).fill(0f),
      10f
    )
    val sigma = Sigma ~ HalfCauchy(0f, 5f)
    val mu = x.dot(Axis[Feature])(beta) +! alpha
    val y = Y ~ Normal.isotropic(mu, sigma)
    (alpha = alpha, beta = beta, sigma = sigma, y = y)
```

The line: 
```scala
val alpha = Alpha ~ Normal(0f, 10f)
```

reads "the site `Alpha` is distributed according to this normal distribution".
It gives back a plain tensor of the site's type (`Tensor0[Float32]`),
which we can use in ordinary dimwit code. 

The code resembles the mathematical notation: one `~` statement per
line, each with the distribution of its variable given the values computed
before it. The statements for $\alpha$, $\beta$ and $\sigma$ are one factor
each. The statement for `Y` is all $N$ factors $\prod_n p(y_n \mid \alpha, \beta, \sigma, x_n)$
at once: `y` is a vector with one entry per sample, and
`Normal.isotropic` is the distribution of $N$ independent normal variables, so
its density is the product of their densities. Two details differ from the
mathematical notation: dimwit parametrises a normal distribution by its
standard deviation, not its variance, so $\mathcal{N}(0, 10^2)$ becomes
`Normal(0f, 10f)`; and the mean `mu` is not a site, because it is not random:
values computed from other variables are ordinary code.

The model returns a named tuple of all its variables. So whenever we call the model, 
we get back a tuple of the values of all its variables. The model needs to return 
all the values that should be available from outside. 


## Features

To run the model, we need some data. We draw 100 samples of
two features at random.

dimwit uses explicit random keys (as in JAX). We split one root key into
independent keys, one for each use in this guide, so that no key is used
twice:

```scala
val (featureKey, priorKey, fixedKey, dataKey, nutsKey, replicateKey) =
  val ks = Key(42).split(6)
  (ks(0), ks(1), ks(2), ks(3), ks(4), ks(5))

val sampleExtent = Axis[Sample] -> 100
val featureExtent = Axis[Feature] -> 2

// independent standard-normal features
val xData = Normal.standardNormal(Shape(sampleExtent, featureExtent)).sample(featureKey)
```

## Drawing from the joint distribution

Applying the model to its inputs, `regression(xData)`, gives a probabilistic program; nothing is drawn until an interpreter runs it.

As mentioned above, when the model is run, it needs a `ProbContext` to interpret the `~` statements. A context that gives the model a meaning in this way is called an
*interpreter*. The simplest one is `ForwardSampler`, which runs the generative recipe: it draws each variable in turn, given the  values drawn before it. Each run is therefore one draw $(\alpha, \beta, \sigma, y)$ from the joint distribution.

```scala
val priorPredictive = ForwardSampler.sample(priorKey, 5)(regression(xData))
```

`ForwardSampler.sample` runs the model 5 times, each with its own key split
from `priorKey`. It gives a
sequence of the model's results, each of which is the named tuple of values the model produces. 
If we want to access the results not by draw, but all values across the draws as one tensor, 
we can transform the result to a named tuple of columns using the `stacked` method:

```scala
val prior = priorPredictive.stacked
```
Here we simply print out the individual values:

```scala
println(s"alpha:   ${prior.alpha}")
// alpha:   [ -1.2888534 -20.063835    1.7018878   8.478633   13.604801 ]
println(s"sigma:   ${prior.sigma}")
// sigma:   [ 0.3119948 23.80437   23.602917   4.175702   3.3923845]
println(s"mean(y): ${prior.y.mean(Axis[Sample])}")
// mean(y): [ -0.7279596 -20.11342     4.23697     8.003561   10.502124 ]
```

The spread of these draws shows how vague our priors are. The values of $y$ on their own are draws from the
*prior predictive* distribution $p(y \mid x)$: what the model expects the data to look like before seeing any.

### Fixing a variable

Next we want to see what the model predicts for the outcomes $y$ if we fix the noise scale $\sigma$ to a given value. This is done by using `observe`, a *handler*: it sits between the model and the interpreter and changes what individual sites do.
`observe` runs a block of code with some sites fixed to given
values. Here we fix the noise scale to 1 and let everything else vary:

```scala
val withFixedSigma =
  ForwardSampler.sample(fixedKey, 5):
    observe(regression.Sigma := Tensor0(1f)):
      regression(xData)
```

```scala
val fixed = withFixedSigma.stacked
```

```scala
println(s"sigma:   ${fixed.sigma}")
// sigma:   [1. 1. 1. 1. 1.]
println(s"mean(y): ${fixed.y.mean(Axis[Sample])}")
// mean(y): [-11.50936    -9.891749  -20.207754  -23.35921   -13.3631735]
```

These are draws from the conditional distribution
$p(\alpha, \beta, y \mid \sigma = 1, x)$: fixing $\sigma$ and running the
recipe is conditioning on $\sigma$. This works because $\sigma$ depends on no
other variable. Knowing it tells us nothing about $\alpha$ and $\beta$, which
the recipe draws from their priors as before, and $y$ is drawn given the
value of $\sigma$ we fixed.

The same is not true for the data, because $y$ depends on $\alpha$, $\beta$
and $\sigma$. Observing `Y` inside `ForwardSampler` would draw the parameters
from their priors, exactly as before, and merely skip drawing $y$: the recipe
runs forwards, and the information in $y$ cannot flow back to the parameters
it depends on. Conditioning on the data means running the recipe backwards,
and that is the task of inference.

So `observe` always means the same thing: this variable has this value.
Whether a computation turns that into the conditional distribution of the
other variables depends on the interpreter. `ForwardSampler` does so only when
the fixed variables depend on no free variable, as for $\sigma$ here. For any
variables, and in particular for the data, this is the job of inference,
which we turn to after making some data.

## Simulating data from known parameters

To check that inference works, we need data for which we know the answer. We
already have everything to make it: we fix all three parameters to chosen
"true" values and run the model forwards. The outcomes are then one draw from
$p(y \mid \alpha, \beta, \sigma, x)$, data that the model itself could have
produced with these parameters:

```scala
val alphaTrue = Tensor0(0.5f)
val betaTrue = Tensor(Shape(featureExtent)).fromArray(Array(-1.5f, 2.0f))
val sigmaTrue = Tensor0(0.8f)

val yData =
  ForwardSampler.run(dataKey):
    observe(
      regression.Alpha := alphaTrue,
      regression.Beta := betaTrue,
      regression.Sigma := sigmaTrue
    ):
      regression(xData)
  .y
```



## Scoring a model

Instead of drawing from the model, we can ask for its density at given values of all variables. `ModelScorer` runs the model and returns the log-density of the joint distribution at the values we fix with `observe`. Here we fix the outcomes to the observed data and the parameters to their true values, and get the log-density of the joint distribution at these values:

```scala
val logDensity = ModelScorer.run:
  observe(
    regression.Y := yData,
    regression.Alpha := alphaTrue,
    regression.Beta := betaTrue,
    regression.Sigma := sigmaTrue
  ):
    regression(xData)
// logDensity: Tensor[EmptyTuple, Float32] = -126.21025
```


## Conditioning on the data

From now on we pretend not to know the true values, and ask what the data
tells us about them. What we want is the *posterior* distribution: the distribution of the
parameters $\theta = (\alpha, \beta, \sigma)$ given the observed outcomes
$y_\text{obs}$. By the definition of conditional probability (Bayes' rule),

$$
p(\theta \mid y_\text{obs}, x)
  = \frac{p(\theta, y_\text{obs} \mid x)}{p(y_\text{obs} \mid x)}
  = \frac{p(\theta)\, p(y_\text{obs} \mid \theta, x)}{p(y_\text{obs} \mid x)}.
$$

The numerator is the joint density, with the outcomes fixed to the
observations. By the factorisation of our model it is the product of two
parts: the *prior* $p(\theta) = p(\alpha)\, p(\beta)\, p(\sigma)$, the first
three lines of the model, and the *likelihood*
$p(y_\text{obs} \mid \theta, x) = \prod_n p(y_{\text{obs},n} \mid \alpha, \beta, \sigma, x_n)$,
the last line, which measures how well the parameters
$\theta$ explain the observed data.

### The posterior as a function of the parameters

As mentioned above, `ModelScorer` evaluates the joint log-density for any assignment of values to
all variables. The outcomes are given, so only the parameters are left to
choose, and for every $\theta$ we can compute

$$
\theta \mapsto \log p(\theta, y_\text{obs} \mid x),
$$

a function of the parameters alone. We can write it down directly, with
`observe` fixing all sites:

```scala
def logJoint(alpha: Float, beta: Array[Float], sigma: Float): Tensor0[Float32] =
  ModelScorer.run:
    observe(
      regression.Y := yData,
      regression.Alpha := Tensor0(alpha),
      regression.Beta := Tensor1(Axis[Feature]).fromArray(beta),
      regression.Sigma := Tensor0(sigma)
    ):
      regression(xData)
```

At the true parameters it is far higher than at, say, $\alpha = 0$,
$\beta = 0$, $\sigma = 1$, which explain the data much worse:

```scala
logJoint(0.5f, Array(-1.5f, 2.0f), 0.8f)
// res6: Tensor[EmptyTuple, Float32] = -126.21025
logJoint(0f, Array(0f, 0f), 1f)
// res7: Tensor[EmptyTuple, Float32] = -454.9481
```

### Finding the parameters: `Latent`

As every inference algorithm needs to evaluate the log-density at many values of the parameters, we turn this function into a first-class value. `Latent` does this: it takes a model with some sites observed and finds the latent sites. 

```scala
val latent = Latent.discover:
  observe(regression.Y := yData):
    regression(xData)
```

```scala
latent.sites.map(_.name)
// res8: Seq[String] = Vector(
//   "regression.Alpha",
//   "regression.Beta",
//   "regression.Sigma"
// )
```

`latent.modelLogDensity` is then the function above. Its argument has the type
`latent.Params`, made for this model: one value per latent site, in one
vector. To evaluate it, `Latent` fixes the latent sites to these values, so
that every site has a value, and runs `ModelScorer`.

Some parameters are constrained: the noise scale $\sigma$, for example, must be positive. Inference algorithms
work best when they can move freely, so the values in `latent.Params` are unconstrained, and `Latent`
transforms them to valid values of the sites. NUTS therefore uses `latent.logDensity`, which is the same
log-density, but corrected for this transformation (by adding the log-Jacobian).

How the values are laid out in the vector is an internal detail, so we do not
read it directly. Instead, we use `latent.result(params)` to get the model's output at
given parameters. With `latent.init`, we can get a useful starting point for inference, in which 
each parameter value is a draw from the prior.

The `latent` is all an inference algorithm needs, and we hand it to NUTS next.

### Running NUTS


NUTS (the No-U-Turn Sampler) is a MCMC method, which can be used to produce a sequence of draws 
from an arbitrary distribution, given that we can obtain the log probability for any parameter 
value. It follows the gradient of the
log-density, which lets it take large steps through the parameter space. It
has tuning parameters, which `NUTS.adapt` sets in a warmup phase. The warmup
also moves the chain away from its starting point, so no draws need to be
discarded afterwards: `adapted.sample` continues where the warmup ended, and
returns the chain; `samples` gives the model's result at each draw, the same
named tuple as the prior predictive draws above. Stacked, `posterior.beta` is
a `Tensor2[Draw, Feature, Float32]`: the draws $\beta^{(s)}$ of the posterior.

```scala
val (warmupKey, sampleKey) = nutsKey.split2()
val adapted = NUTS.adapt(latent, warmupKey, latent.init, numSteps = 1000)
val nSamples = 2000
val nutsChain = adapted.sample(sampleKey, nSamples)
val posterior = nutsChain.samples.stacked
```

An expectation under the posterior is estimated by the average over the draws,
e.g. the posterior mean of $\beta$, $\frac{1}{S}\sum_s \beta^{(s)}$:

```scala
posterior.beta.mean(Axis[Draw])
// res9: Tensor[Tuple1[Feature], Float32] = [-1.5932088  1.8801036]
```

### Checking the result

Finally we summarise the posterior and compare it with the true values.
`Summary.summary` takes a sequence of chains, here just one, and picks the
quantities to summarise from the model's result at each draw, as a named
tuple. It gives one row per element of each quantity, with estimates from the
draws: the posterior mean, the posterior standard deviation and the 94%
highest density interval (HDI), the narrowest interval that holds 94% of the
draws. The HDI is a *credible interval*: given the data, the parameter lies in
it with probability 0.94. The last two columns are diagnostics, which we come
back to below.

```scala
println(summary(Seq(nutsChain))(s => (alpha = s.alpha, beta = s.beta, sigma = s.sigma)))
// parameter      mean        sd    hdi 3%   hdi 97%   rhat     ess
// alpha         0.622     0.074     0.481     0.761  1.001    2225
// beta[0]      -1.593     0.081    -1.746    -1.441  1.000    2502
// beta[1]       1.880     0.079     1.720     2.019  1.000    2294
// sigma         0.755     0.055     0.659     0.861  1.000    2215
println(s"true values: alpha $alphaTrue, beta $betaTrue, sigma $sigmaTrue")
// true values: alpha 0.5, beta [-1.5  2. ], sigma 0.8
```

All true values lie inside their 94% intervals. They do not match the
posterior means exactly: with only 100 noisy observations, the data leaves
some uncertainty about the parameters, and the standard deviations and
intervals tell us how much.

Each draw also comes with diagnostic information from the sampler. A healthy
run has no divergent transitions and a reasonably high acceptance rate:

```scala
val divergences = nutsChain.numDivergent
// divergences: Int = 0
val meanAcceptance = nutsChain.infos.map(_.acceptanceRate).sum / nutsChain.size
// meanAcceptance: Double = 0.9314999646544456
```

### Running several chains

One chain cannot tell us whether it has explored the whole posterior. The
standard check is to run several chains from different starting points and
compare them. We can use `latent.initRandom` to draw a random starting point for 
each run:

```scala
def chain(key: Key, start: latent.Params) =
  val (warmupKey, sampleKey) = key.split2()
  val adapted = NUTS.adapt(latent, warmupKey, start)
  adapted.sample(sampleKey, 1000)
```

To run the chains at the same time, we run each in a `Future`:

```scala
import scala.concurrent.{Await, Future, blocking}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration

val Seq(initKey, chainsKey) = nutsKey.split(2)
val starts = initKey.split(4).map(latent.initRandom(_))
val runs = chainsKey.split(4).zip(starts).map((key, start) => Future(blocking(chain(key, start))))
val chains = Await.result(Future.sequence(runs), Duration.Inf)
```

The summary of all chains pools their draws. Its two diagnostic columns
compare the chains: `rhat` (R-hat) compares the variance between the chains
with the variance within them. Values close to 1 mean they agree, and values
above about 1.01 are a warning. `ess`, the effective sample size, estimates
how many independent draws the correlated draws of the chains are worth:

```scala
println(summary(chains)(s => (alpha = s.alpha, beta = s.beta, sigma = s.sigma)))
// parameter      mean        sd    hdi 3%   hdi 97%   rhat     ess
// alpha         0.621     0.076     0.482     0.768  1.001    4384
// beta[0]      -1.590     0.080    -1.742    -1.439  1.000    4382
// beta[1]       1.880     0.078     1.735     2.024  0.999    5072
// sigma         0.757     0.054     0.659     0.858  1.000    3996
```

## More questions the posterior distribution can answer

The posterior draws are draws of the latent parameters $\theta$ only, but the joint distribution
still tells us how data arises given $\theta$. If we fix the parameters to a
posterior draw and run the recipe forwards, we get a new data set that the
model considers plausible after having seen the data. Each pair
$(\theta, y_\text{rep})$ is a draw from the joint distribution of parameters
and new data given the observed data. Ignoring $\theta$, as in the prior
predictive check, leaves draws from the *posterior predictive* distribution
$p(y_\text{rep} \mid y_\text{obs}, x)$.

No new machinery is needed: this is the same model, the same `observe` and the
same `ForwardSampler` as in the prior predictive check. Only the values we fix
are different. Fixing the parameters is plain conditioning here, because they
are drawn before $y$. Given the samples of the chain, `ForwardSampler.sample` runs
the model once for each of them; the function gets the sample:

```scala
val replicated =
  ForwardSampler.sample(replicateKey, nutsChain.samples): s =>
    observe(
      regression.Alpha := s.alpha,
      regression.Beta := s.beta,
      regression.Sigma := s.sigma
    ):
      regression(xData)
```

A *posterior predictive check* compares the replicated data sets with the
observed one. If the model describes the data well, the observed data should
look like a typical replication. We compare them through a statistic, here the
standard deviation of the outcomes, $T(y) = \mathrm{sd}(y)$, and ask how
often a replication is more spread out than the data:

$$
p = P\big(T(y_\text{rep}) > T(y_\text{obs}) \mid y_\text{obs}, x\big).
$$

As for the posterior mean, the fraction of replications for which this holds
estimates this probability:

```scala
val replicatedSd = replicated.stacked.y.std(Axis[Sample])
```

```scala
val observedSd = yData.std
// observedSd: Tensor[EmptyTuple, Float32] = 2.5420456
val pValue = (replicatedSd >! observedSd).asFloat32.mean
// pValue: Tensor[EmptyTuple, Float32] = 0.52000004
```

A value close to 0 or 1 would mean that the observed spread is unusual under
the model. Since we simulated the data from the model itself, we expect a
value well away from both.

## Composing models

The `regression` model above tells the whole story in one method. As models grow, it
helps to build them from smaller models.

The joint density of the regression has two factors, the prior
$p(\theta) = p(\alpha)\, p(\beta)\, p(\sigma)$ and the likelihood
$p(y \mid \theta, x)$. Each of them is a distribution of some variables, possibly given
other values, and that is exactly what a model describes: the distribution of its
sites, given the arguments of its `apply`. So we can write the prior and the
likelihood as models of their own, and the regression as a model composed of the two:

```scala
object composedRegression extends Model:

  type Params = (alpha: Tensor0[Float32], beta: Tensor1[Feature, Float32], sigma: Tensor0[Float32])

  // p(θ)
  object prior extends Model:
    object Alpha extends Site[Tensor0[Float32]]
    object Beta extends Site[Tensor1[Feature, Float32]]
    object Sigma extends Site[Tensor0[Float32]]

    def apply(features: AxisExtent[Feature], betaScale: Float)(using ProbContext): Params =
      val alpha = Alpha ~ Normal(0f, 10f)
      val beta = Beta ~ Normal.isotropic(Tensor1(features).fill(0f), betaScale)
      val sigma = Sigma ~ HalfCauchy(0f, 5f)
      (alpha = alpha, beta = beta, sigma = sigma)

  // p(y | θ, x)
  object likelihood extends Model:
    object Y extends Site[Tensor1[Sample, Float32]]

    def apply(x: Tensor2[Sample, Feature, Float32], params: Params)(using ProbContext) =
      val mu = x.dot(Axis[Feature])(params.beta) +! params.alpha
      Y ~ Normal.isotropic(mu, params.sigma)

  // p(θ, y | x) = p(θ) p(y | θ, x)
  def apply(x: Tensor2[Sample, Feature, Float32], betaScale: Float = 10f)(using ProbContext) =
    val params = prior(x.extent(Axis[Feature]), betaScale)
    val y = likelihood(x, params)
    (alpha = params.alpha, beta = params.beta, sigma = params.sigma, y = y)
```

A model uses another model by calling it, like a function. Here, `apply` runs the
prior, and passes the parameters it returns to the likelihood. This is the product
$p(\theta)\, p(y \mid \theta, x)$. The likelihood takes the parameters as
ordinary tensors: it does not know where they come from, just as the notation
$p(y \mid \theta, x)$ does not say how $\theta$ is distributed.

The sites belong to the model that declares them, and are named by their path. The
composed model is used like any other, for example to find its latent sites:

```scala
val composedLatent = Latent.discover:
  observe(composedRegression.likelihood.Y := yData):
    composedRegression(xData)
```

```scala
composedLatent.sites.map(_.name)
// res13: Seq[String] = Vector(
//   "composedRegression.prior.Alpha",
//   "composedRegression.prior.Beta",
//   "composedRegression.prior.Sigma"
// )
```

`composedRegression` has its own sites, but it describes the same distribution as
`regression`. At the true parameter values, it gives the same log-density as we
computed above:

```scala
val composedLogDensity = ModelScorer.run:
  import composedRegression.prior.{Alpha, Beta, Sigma}
  import composedRegression.likelihood.Y
  observe(Y := yData, Alpha := alphaTrue, Beta := betaTrue, Sigma := sigmaTrue):
    composedRegression(xData)
// composedLogDensity: Tensor[EmptyTuple, Float32] = -126.21025

(logDensity, composedLogDensity)
// res14: Tuple2[Tensor0[Float32], Tensor0[Float32]] = (-126.21025, -126.21025)
```

As the prior is a model, we can also run it on its own. Here we draw from a prior
that is tighter on the weights:

```scala
val tightPrior = ForwardSampler.sample(priorKey, 5):
  composedRegression.prior(featureExtent, betaScale = 1f)
// tightPrior: Seq[NamedTuple[Tuple3["alpha", "beta", "sigma"], Tuple3[Tensor0[Float32], Tensor1[Feature, Float32], Tensor0[Float32]]]] = Vector(
//   (-1.2888534, [2.0225081 0.0529228], 0.3119948),
//   (-20.063835, [-0.4250271 -1.4917475], 23.80437),
//   (1.7018878, [0.38248122 1.6469454 ], 23.602917),
//   (8.478633, [ 1.1400231 -1.4514439], 4.175702),
//   (13.604801, [ 0.44079718 -3.3328636 ], 3.3923845)
// )

tightPrior.stacked.beta
// res15: Tensor[*:[Draw, Tuple1[Feature]], Float32] = [[ 2.0225081   0.0529228 ]
//  [-0.4250271  -1.4917475 ]
//  [ 0.38248122  1.6469454 ]
//  [ 1.1400231  -1.4514439 ]
//  [ 0.44079718 -3.3328636 ]]
```

The regression with this prior is `composedRegression(xData, betaScale = 1f)`. The
likelihood does not change, and neither do the sites: it is a different distribution
of the same variables.

Things to keep in mind when composing:

- A model needs a `ProbContext`, so it can only be called
  from another model, a handler or an interpreter. Calling it anywhere else is a
  compile error.
- A site is identified by its object: two different objects are different
  sites, even if they share a name. Each site may be sampled only once per
  run when it is observed, traced or inferred; there, sampling it twice is an
  error.
- A model without inputs is called with empty parentheses, `m()`. Passing `m`
  itself compiles, but as a program that samples nothing; `observe` then
  reports that the model samples no sites.

## Summary: from mathematics to code

Most steps of this guide were questions asked of one joint distribution, and
each has a direct counterpart in the code:

| Mathematics | Code |
| --- | --- |
| The joint distribution $p(\theta, y \mid x)$ | `regression(xData)` |
| A draw $(\theta, y) \sim p(\theta, y \mid x)$ | `ForwardSampler.run(key)(regression(xData))` |
| A draw $y \sim p(y \mid \theta, x)$ for fixed $\theta$ | `ForwardSampler.run(key)(observe(regression.Alpha := …, …)(regression(xData)))` |
| The log-density $\log p(\theta, y \mid x)$ at given values | `ModelScorer.run(observe(regression.Y := …, regression.Alpha := …, …)(regression(xData)))` |
| $\theta \mapsto \log p(\theta, y_\text{obs} \mid x)$, the log posterior up to a constant | `latent.modelLogDensity`, with `latent = Latent.discover(observe(regression.Y := yData)(regression(xData)))` |
| Draws $\theta^{(s)} \sim p(\theta \mid y_\text{obs}, x)$ | `NUTS.adapt(latent, …).sample(…).samples` |
| Posterior means, standard deviations, credible intervals | `summary(chains)(…)` |
| Draws $y_\text{rep} \sim p(y_\text{rep} \mid y_\text{obs}, x)$ | `ForwardSampler.sample(key, chain.samples)(s => observe(regression.Alpha := s.alpha, …)(regression(xData)))` |
| Prior times likelihood, $p(\theta)\, p(y \mid \theta, x)$ | `composedRegression(xData)`, which runs the models `prior` and `likelihood` |
