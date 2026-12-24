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

Every task in this guide is a question asked of this one joint distribution.
The two most basic questions are: what do draws from it look like, and what is
its density at given values of all variables? The most important question, however,  starts from the outcomes $y_\text{obs}$ we have
actually observed and asks: if we fix $y$ to $y_\text{obs}$, what does this tell us
about the remaining *latent* variables, or in other words, what is the *posterior*   distribution $p(\alpha, \beta, \sigma \mid y_\text{obs}, x)$. 

Let's see how to answer these questions in WitDraw. 

## Setup

We import [dimwit](https://github.com/dimwit-dev/dimwit), which provides the
tensors and distributions, and WitDraw itself:

```scala
import dimwit.*
import dimwit.stats.*
import witdraw.*
import witdraw.inference.NUTS
import witdraw.inference.Summary.summary
```

Every program that uses dimwit must initialise the dimwit runtime first:

```scala
dimwit.initialize()
```

## Sites

For each random variable we want to model, we declare a *site*. 
The site is a singleton object that identifies the name of the variable and the type of its value. The type is a named DimWit tensor. Hence we have to 
define for each axis of the tensor the label which this axis represents. In this example, we have two axes: `Feature` for the features and `Sample` for the samples.

```scala
trait Feature derives Label
trait Sample derives Label
```

## Writing the model

A model in WitDraw is an object that extends `Model`. It holds its random
variables, one site each, and an `apply` method that samples them. The method takes a
`ProbContext` as a parameter: a context that is provided later on to
interpret the model when it is run.

```scala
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
val beta = Beta ~ Normal.isotropic(...)
```

reads "the site `Beta` is distributed according to this normal distribution".
It gives back a plain tensor of the site's type (`Tensor1[Feature, Float32]`),
which we can use in ordinary dimwit code. *Which* tensor depends on the
context the model runs in: a sampler draws one, a scorer uses a value we
give it.

Line by line, this is the model from the beginning: one `~` statement per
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

The model returns a named tuple of all its variables. This is what
`ForwardSampler` gives back, so naming the fields makes the samples easy to
use.

The variables belong to the model, as in the mathematics: outside the object
we write `regression.Y`, the $y$ of the regression, and the site is named
`regression.Y` in printouts and error messages. `regression(xData)`
calls `apply`: it is the joint distribution $p(\theta, y \mid x)$ for the
features `xData`.


## Features

The model needs features to run: they are its inputs. We draw 100 samples of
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

The features are drawn independently on purpose. If one feature were a
multiple of the other, only a combination of the weights could be learned
from the data, and no inference algorithm could recover the weights.

## Drawing from the joint distribution

As mentioned above, when the model is run, it needs a `ProbContext` to interpret the `~` statements. A context that gives the model a meaning in this way is called an
*interpreter*. The simplest one is `ForwardSampler`, which runs the generative recipe: it draws each variable in turn, given the  values drawn before it. Each run is therefore one draw $(\alpha, \beta, \sigma, y)$ from the joint distribution.

```scala
val priorPredictive = ForwardSampler.sample(priorKey, 5)(regression(xData))
```

`ForwardSampler.sample` runs the model 5 times, each with its own key split
from `priorKey`; `ForwardSampler.run(key)(regression(xData))` runs it once. It gives a
sequence of the model's results, one named tuple per draw; the 5 runs are one
vectorised run of the model. To read the draws together, `stacked` stacks them
along an axis `Draw`, field by field: `priorPredictive.stacked.y` is a
`Tensor2[Draw, Sample, Float32]`. A single quantity can be stacked on its own,
as in `priorPredictive.map(_.y).stacked`.

The `y` values on their own are draws from the *prior predictive* distribution
$p(y \mid x)$: what the model expects data to look like before seeing any.
(Ignoring variables in draws from a joint distribution gives draws from the
marginal distribution of the rest.)

Stacked, the draws of each quantity can be printed side by side, and reduced
over the samples of each draw:

```scala
val prior = priorPredictive.stacked
// prior: NamedTuple[Tuple4["alpha", "beta", "sigma", "y"], *:[Tensor[*:[Draw, EmptyTuple], Float32], *:[Tensor[*:[Draw, Tuple1[Feature]], Float32], *:[Tensor[*:[Draw, EmptyTuple], Float32], *:[Tensor[*:[Draw, Tuple1[Sample]], Float32], EmptyTuple]]]]] = (
//   [ 4.948294  18.574047  -5.672782   6.8401365  9.571086 ],
//   [[ -1.2888534   -7.7307854 ]
//  [-20.063835    -0.15109101]
//  [  1.7018878   10.334023  ]
//  [  8.478633    16.755056  ]
//  [ 13.604801     2.0139322 ]],
//   [73.69982    2.843451   2.526843  11.84536    2.9637825],
//   [[ 1.22760220e+01 -7.73354950e+01 -7.51111374e+01  2.65737286e+01
//    6.73858948e+01 -4.39240303e+01  3.48905849e+00  6.04104767e+01
//   -1.15327120e+01  6.72859726e+01 -2.47474384e+01 -3.14193325e+01
//    2.15473347e+01 -2.85139313e+01  9.02286224e+01 -7.90387344e+01
//   -6.19539528e+01 -4.05510941e+01  3.44715118e+01  2.50836353e+01
//    8.26278381e+01  2.03412056e+00 -1.21944847e+01 -5.22162247e+00
//    4.97406387e+00 -3.54371109e+01  1.17046402e+02  7.08818512e+01
//   -6.08153419e+01  7.55560913e+01 -1.52721815e+01  1.89588470e+01
//   -1.89648418e+01  5.32361317e+00 -6.65193024e+01  2.03411522e+01
//    1.26105858e+02  1.72638336e+02 -3.74873657e+01 -1.78761444e+01
//   -6.25159492e+01 -4.74768486e+01  2.74114761e+01 -8.04838943e+01
//    2.15360661e+01  2.14786196e+00  3.93402405e+01  8.72843933e+01
//    1.86067181e+01 -7.65590897e+01  3.11667900e+01 -4.28628159e+01
//    2.27883720e+00  6.57254181e+01  1.08382233e+02  6.93404236e+01
//    6.98944016e+01  6.19235382e+01 -4.86716690e+01  7.75582170e+00
//   -6.49045486e+01 -9.29506683e+01  1.20192909e+02  1.02120895e+02
//    6.46153259e+01 -2.59397335e+01  4.01309357e+01 -2.88595057e+00
//    6.13176651e+01 -5.24285240e+01  8.00804329e+00 -8.82549515e+01
//    1.09433380e+02  1.14807777e+02  4.41018028e+01 -9.98404770e+01
//   -1.14697586e+02 -9.50241280e+00  3.73097763e+01 -1.10714855e+01
//   -4.91526604e+01  3.38223839e+00 -7.89682083e+01 -1.30127144e+00
//   -2.52710171e+01  1.13537811e+02 -4.41173935e+01 -5.74051971e+01
//    4.08672867e+01  3.69353175e+00  8.57410431e+01 -8.42028198e+01
//   -1.33470398e+02  5.32372437e+01 -5.10180206e+01 -2.32596245e+01
//   -9.88523102e+00 -1.40241486e+02 -8.21511078e+01 -1.31573524e+01]
//  [ 2.14094086e+01 -6.89684963e+00  1.52637415e+01  2.12973833e+00
//    5.48661156e+01  1.19176044e+01 -1.72870884e+01  2.63700142e+01
//    1.97971420e+01  3.64018250e+01  6.17303429e+01  3.27251816e+01
//    1.76887150e+01 -1.84249668e+01 -6.48900700e+00  1.41288824e+01
//   -1.21602714e-01  3.34246368e+01  2.83994789e+01  4.03726578e+01
//    1.28368311e+01  2.44773788e+01  1.18250198e+01  2.82756653e+01
//    1.39394894e+01  2.12487240e+01  2.16941814e+01 -1.56242228e+00
//    1.68289375e+01  1.54028721e+01 -1.81883125e+01  1.96537418e+01
//   -7.27495289e+00  6.54274445e+01  8.77479553e+00  1.20484471e+00
//    1.67759895e+01  6.29522038e+00  1.83339157e+01  2.47964039e+01
//    2.97893066e+01  4.01276779e+01  4.25016899e+01  1.12382011e+01
//    1.07551298e+01  2.31383705e+00  4.01383162e-01  1.42785912e+01
//    3.60631027e+01  3.15070114e+01  3.05380402e+01  1.83746109e+01
//    5.49125195e+00  2.36304245e+01  1.55085812e+01 -2.39526443e+01
//    3.09669895e+01 -1.53942070e+01  2.51996460e+01  1.95068665e+01
//   -1.98058376e+01  6.59816208e+01  4.48159065e+01  5.72192383e+01
// ...
println(s"alpha:   ${prior.alpha}")
// alpha:   [ 4.948294  18.574047  -5.672782   6.8401365  9.571086 ]
println(s"sigma:   ${prior.sigma}")
// sigma:   [73.69982    2.843451   2.526843  11.84536    2.9637825]
println(s"mean(y): ${prior.y.mean(Axis[Sample])}")
// mean(y): [ 2.6196764 18.299952  -4.9651318  7.6263695 10.114494 ]
```

The spread of these draws shows how vague our priors are.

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
// fixed: NamedTuple[Tuple4["alpha", "beta", "sigma", "y"], *:[Tensor[*:[Draw, EmptyTuple], Float32], *:[Tensor[*:[Draw, Tuple1[Feature]], Float32], *:[Tensor[*:[Draw, EmptyTuple], Float32], *:[Tensor[*:[Draw, Tuple1[Sample]], Float32], EmptyTuple]]]]] = (
//   [ 3.5651138e+00  1.8374791e-02  2.3408831e+01  6.7704904e-01
//  -1.0144854e+01],
//   [[-11.895989    2.1328435]
//  [-11.088266   -5.6470566]
//  [-19.724977   -7.0972176]
//  [-22.652376    1.2591158]
//  [-12.875806   -2.1568754]],
//   [1. 1. 1. 1. 1.],
//   [[  1.1838485  -10.156672    -2.2436764   -6.078116    28.219313
//     0.65822697 -14.594513     2.4720922    6.4226794   16.888083
//    29.557274    15.099695     2.03506    -17.68033    -18.1248
//     3.936785    -8.8785925   13.679874     5.3904057   20.528677
//    -3.0036201    8.10373     -0.7545511    4.3339767    4.322262
//     9.8534565   10.905566    -5.2833424    5.6842284   -0.07789588
//   -13.171009     0.13733375 -12.818478    32.71595      4.5405545
//    -5.71468     -0.2893437   -3.2152119    0.5796212    6.5418406
//    16.450006    16.479769    16.005375     8.037603    -0.89902246
//   -10.076931    -6.300754     2.1414285   16.316513    12.297388
//    10.542797     5.2129083   -5.3071494    0.37215415   2.8636703
//   -22.928402     6.893876   -17.334042    10.99585      2.236876
//   -17.446161    30.192743    14.910072    22.503029    -7.8423023
//    -2.911176   -19.069122    -7.537953     4.804157    -4.214793
//     7.994183    17.169197    -4.0075836  -15.963628    -4.5536137
//     2.0216231   17.834736    15.738427    17.292322    10.163449
//    -3.474308    -8.328117    -1.1513256    3.3935275    1.01802
//    -2.1076221    4.1316934    0.45096904  10.953272   -10.560752
//     8.991127    22.183947    10.730617    13.298996    23.583801
//    -1.8144451  -14.537008     1.2685517   12.875308    17.445549  ]
//  [  1.3744597  -15.698156    -5.1867967   -1.7521597   17.974463
//    -1.639986   -19.988832     3.5528834   -3.5847547    1.2041392
//    22.125309     0.3851161   -7.907052   -24.116076    -3.2349331
//     0.75095934 -12.970289     2.729558     5.459166    11.470417
//     2.689467   -10.201876    -4.855287     7.006451    -5.052409
//   -11.635599    -8.130947   -13.780959     0.75869113   4.635978
//   -28.77468      5.6198273  -14.679713    20.036512   -16.618896
//   -13.756373     9.220773    -7.154554     5.8995147    5.983763
//    -9.181645     7.7264256   15.943463   -10.598917    -3.5045686
//    -7.0680428   -6.6226783   -4.83488      5.1106486    3.9013329
//     0.7427889   -0.88546646  -6.504259     6.647815   -12.891598
//   -22.750467    11.47448    -17.97064      3.6679373    5.761132
//   -21.563745    26.545782    28.452618    24.74761      1.8711865
//     3.887319    -3.946648    -8.848664    -4.908062   -12.630961
//     5.0039806    7.5849032   -1.849453   -10.51777     -4.870602
//    -1.503234     4.4914675   -3.7967458   20.754803    -0.35620463
//    -0.61683345  -6.6075463   -6.684007   -17.413914    -6.2093935
//    -7.2864695    1.2296019  -10.589653    -8.425272   -11.446403
//     5.948598    20.35011     12.928615    18.836771    14.423309
//    -9.497226   -19.517666     2.2968886   10.831744    15.958454  ]
// ...
println(s"sigma:   ${fixed.sigma}")
// sigma:   [1. 1. 1. 1. 1.]
println(s"mean(y): ${fixed.y.mean(Axis[Sample])}")
// mean(y): [  3.41135     -0.9662272   21.990723     0.06789482 -10.584734  ]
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
.item
// logDensity: Float = -122.983185F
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
def logJoint(alpha: Float, beta: Array[Float], sigma: Float): Float =
  ModelScorer.run:
    observe(
      regression.Y := yData,
      regression.Alpha := Tensor0(alpha),
      regression.Beta := Tensor1(Axis[Feature]).fromArray(beta),
      regression.Sigma := Tensor0(sigma)
    ):
      regression(xData)
  .item
```

At the true parameters it is far higher than at, say, $\alpha = 0$,
$\beta = 0$, $\sigma = 1$, which explain the data much worse:

```scala
logJoint(0.5f, Array(-1.5f, 2.0f), 0.8f)
// res6: Float = -122.983185F
logJoint(0f, Array(0f, 0f), 1f)
// res7: Float = -446.39737F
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

`latent.logDensity` is then the function above. Its argument has the type
`latent.Params`, made for this model: one value per latent site, in one
vector. To evaluate it, `Latent` fixes the latent sites to these values, so
that every site has a value, and runs `ModelScorer`.

How the values are laid out in the vector is an internal detail, so we do not
read it directly: `latent.result(params)` gives what the model returns at
given parameters, the same named tuple as the prior predictive draws above.
`latent.init` is a starting point for inference: the values of the traced
run, i.e. one draw of the parameters from the prior.

The `latent` is all an inference algorithm needs, and we hand it to NUTS next.

### Running NUTS

An MCMC method produces a sequence of draws
$\theta^{(1)}, \dots, \theta^{(S)}$, a *chain*, whose distribution approaches
the posterior. Each step moves from the current draw to a new one, using only
the log-density. Averages over the draws then estimate averages over the
posterior: the posterior mean $E[\alpha \mid y_\text{obs}, x]$, for example,
is estimated by $\frac{1}{S} \sum_s \alpha^{(s)}$.

NUTS (the No-U-Turn Sampler) is such a method. It follows the gradient of the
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
// res9: Tensor[Tuple1[Feature], Float32] = [-1.4950397  1.9781526]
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
// alpha         0.408     0.074     0.259     0.544  1.000    2430
// beta[0]      -1.495     0.080    -1.652    -1.351  1.000    2418
// beta[1]       1.978     0.075     1.832     2.112  1.000    2129
// sigma         0.743     0.055     0.643     0.843  1.000    1866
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
// meanAcceptance: Double = 0.910608547002077
```

### Running several chains

One chain cannot tell us whether it has explored the whole posterior. The
standard check is to run several chains from different starting points and
compare them. `latent.initRandom` draws a random starting point, as Stan
does. A chain is ordinary code: here a
warmup that tunes NUTS for this chain alone, followed by sampling.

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
// alpha         0.408     0.074     0.271     0.550  1.000    4308
// beta[0]      -1.496     0.080    -1.648    -1.347  1.000    4029
// beta[1]       1.982     0.078     1.837     2.133  0.999    4853
// sigma         0.744     0.054     0.637     0.838  0.999    3926
```

The rows of `beta` are numbered by default; `summary(chains, Axis[Feature].names(...))`
names them. The diagnostics on their own, as tensors, are
`Diagnostics.rhat` and `Diagnostics.ess`, both in `witdraw.inference`.

NUTS is not the only inference method: `MAP(latent)` finds the posterior mode,
and `Laplace(latent)` approximates the posterior by a Gaussian around its mode
and is run like NUTS. Both are in `witdraw.inference` and take the same
`latent`.

## Asking the posterior new questions

The posterior draws are draws of $\theta$ only, but the joint distribution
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
are drawn before $y$. Given the chain, `ForwardSampler.sample` runs the model
once for each of its draws; the function gets the model's result at the draw,
and the runs are one vectorised run, as before:

```scala
val replicated =
  ForwardSampler.sample(replicateKey, nutsChain): s =>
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
val observedSd = yData.std.item
// observedSd: Float = 2.5595632F
val pValue =
  (replicatedSd > Tensor.like(replicatedSd).fill(observedSd)).asFloat32.mean.item
// pValue: Float = 0.503F
```

A value close to 0 or 1 would mean that the observed spread is unusual under
the model. Since we simulated the data from the model itself, we expect a
value well away from both.

## Composing models

`regression` above tells the whole story in one method. As models grow, it
helps to write them in parts. There are two kinds of parts, and the question
that tells them apart is: *does the part bring new random variables?*

- A part that is a factor of the model's distribution, such as the prior
  $p(\theta)$ or the likelihood $p(y \mid \theta, x)$, brings no new variables:
  it describes variables the model already has. It is a method of the model,
  and samples the model's sites.
- A part with random variables of its own, such as a linear predictor with
  its own weights, is a model itself. A larger model is built from such
  models, each with its own sites.

### Parts of one model: prior and likelihood

The joint density of the regression has two factors, the prior
$p(\theta) = p(\alpha)\, p(\beta)\, p(\sigma)$ and the likelihood
$p(y \mid \theta, x)$. Written as separate methods, they let us try the same
likelihood with different priors. Here is the regression again, written in
parts:

```scala
object factoredRegression extends Model:
  object Alpha extends Site[Tensor0[Float32]]
  object Beta extends Site[Tensor1[Feature, Float32]]
  object Sigma extends Site[Tensor0[Float32]]
  object Y extends Site[Tensor1[Sample, Float32]]

  type Params = (alpha: Alpha.Value, beta: Beta.Value, sigma: Sigma.Value)

  // p(θ): samples the parameters and returns them as a named tuple
  def vaguePrior(nFeatures: Int)(using ProbContext): Params =
    val alpha = Alpha ~ Normal(0f, 10f)
    val beta = Beta ~ Normal.isotropic(
      Tensor1(Axis[Feature] -> nFeatures).fill(0f),
      10f
    )
    val sigma = Sigma ~ HalfCauchy(0f, 5f)
    (alpha = alpha, beta = beta, sigma = sigma)

  // p(y | θ, x): the parameters are ordinary tensors
  def likelihood(x: Tensor2[Sample, Feature, Float32], params: Params)(using
      ProbContext
  ) =
    val mu = x.dot(Axis[Feature])(params.beta) +! params.alpha
    Y ~ Normal.isotropic(mu, params.sigma)

  // p(θ) p(y | θ, x), for a prior of our choice
  def apply(x: Tensor2[Sample, Feature, Float32], prior: ProbProg[Params])(using
      ProbContext
  ) =
    val params = prior
    val y = likelihood(x, params)
    (alpha = params.alpha, beta = params.beta, sigma = params.sigma, y = y)
```

The likelihood takes the parameters as ordinary tensors. Like the bar in
$p(y \mid \theta, x)$, its signature says that it depends on the parameters,
without knowing where they come from. The full model, `apply`, is their
product: it runs the prior, then the likelihood with the parameters the
prior returned. It takes the prior as an input, so that we can swap it. A
program passed around as a value has the type `ProbProg[A]`, short for the
context function type `ProbContext ?=> A`. Writing `prior` inside `apply`
runs it, in the model's own context.

`factoredRegression` is a model of its own, with its own sites, but it has the
same distributions as `regression`. Both give the same log-density at the
true parameter values:

```scala
val nFeatures = xData.shape(Axis[Feature])
// nFeatures: Int = 2

val inOne = ModelScorer.run:
  observe(
    regression.Y := yData,
    regression.Alpha := alphaTrue,
    regression.Beta := betaTrue,
    regression.Sigma := sigmaTrue
  )(regression(xData))
// inOne: Tensor[EmptyTuple, Float32] = -122.983185

val inParts = ModelScorer.run:
  import factoredRegression.{Alpha, Beta, Sigma, Y, vaguePrior}
  observe(Y := yData, Alpha := alphaTrue, Beta := betaTrue, Sigma := sigmaTrue):
    factoredRegression(xData, vaguePrior(nFeatures))
// inParts: Tensor[EmptyTuple, Float32] = -122.983185

(inOne.item, inParts.item)
// res13: Tuple2[Float, Float] = (-122.983185F, -122.983185F)
```

Trying a different prior does not touch the likelihood. Any program that
samples the parameters and returns `Params` fits, for example one with
tighter priors on the weights. It describes the same variables, so it
samples the same sites. In a program of our own it would be one more method
of `factoredRegression`; written outside, as here, it names the sites with
the model's name:

```scala
def tightPrior(nFeatures: Int)(using ProbContext): factoredRegression.Params =
  val alpha = factoredRegression.Alpha ~ Normal(0f, 10f)
  val beta = factoredRegression.Beta ~ Normal.isotropic(
    Tensor1(Axis[Feature] -> nFeatures).fill(0f),
    1f
  )
  val sigma = factoredRegression.Sigma ~ HalfCauchy(0f, 5f)
  (alpha = alpha, beta = beta, sigma = sigma)

val tightSamples = priorKey.split(5).map { k =>
  ForwardSampler.run(k)(factoredRegression(xData, tightPrior(nFeatures)))
}
```

With either prior, the draws, the observations and the posterior are about
the same variables, `factoredRegression.Alpha` and so on: a different prior
is a different distribution on the same $\theta$, not a new $\theta$.

### Models built from models

A part with variables of its own is a model. Suppose the noise is not the
same for every sample, but grows or shrinks with the features: its log is
linear in the features, just like the mean,

$$
y_n \sim \mathcal{N}\big(a + x_n^\top b,\; \exp(c + x_n^\top d)\big).
$$

The mean and the log-scale are two linear predictors, each with an intercept
and weights of its own. We write the linear predictor once, as a trait that
extends `Part`, and use it twice:

```scala
trait Linear extends Part:
  object Intercept extends Site[Tensor0[Float32]]
  object Weights extends Site[Tensor1[Feature, Float32]]

  def apply(x: Tensor2[Sample, Feature, Float32])(using ProbContext) =
    val intercept = Intercept ~ Normal(0f, 1f)
    val weights = Weights ~ Normal.isotropic(
      Tensor1(x.extent(Axis[Feature])).fill(0f),
      1f
    )
    x.dot(Axis[Feature])(weights) +! intercept

object heteroscedastic extends Model:
  object mean extends Linear, Model
  object logScale extends Linear, Model
  object Y extends Site[Tensor1[Sample, Float32]]

  def apply(x: Tensor2[Sample, Feature, Float32])(using ProbContext) =
    val mu = mean(x)
    val sigma = logScale(x).exp
    Y ~ Normal(mu, sigma)
```

Each object that extends `Linear` is one instance of it, with its own sites,
named by its path in the model. It also extends `Model`, as every object that
is a model does; leaving it out is a compile error. The combined model is used like any other;
here are the sites it has to infer:

```scala
val heteroLatent = Latent.discover:
  observe(heteroscedastic.Y := yData)(heteroscedastic(xData))
// heteroLatent: Latent {
  type Result >: Tensor[Tuple1[Sample], Float32] <: Tensor[Tuple1[Sample], Float32]
} = witdraw.Latent$$anon$4@7223bcde

heteroLatent.sites.map(_.name)
// res14: Seq[String] = Vector(
//   "heteroscedastic.mean.Intercept",
//   "heteroscedastic.mean.Weights",
//   "heteroscedastic.logScale.Intercept",
//   "heteroscedastic.logScale.Weights"
// )
```

Any model can become a part of a larger one unchanged: `regression` could be
an object inside a model of several studies, and its sites would then be
named by that path.

Things to keep in mind when composing:

- A part that samples sites needs a `ProbContext`, so it can only be called
  from a model, a handler or an interpreter. Calling it anywhere else is a
  compile error.
- A site is identified by its object: two different objects are different
  sites, even if they share a name. Each site may be sampled only once per
  run when it is observed, traced or inferred; there, sampling it twice is an
  error. This is why a part used twice must be a model: each use needs sites
  of its own.
- Data is an argument of `apply`, never of the model's constructor: each new
  instance of a model has new sites, so observations of one instance do not
  apply to another.
- A model without inputs is called with empty parentheses, `m()`. Passing `m`
  itself compiles, but as a program that samples nothing; `observe` then
  reports that the model samples no sites.

## Summary: from mathematics to code

Every step of this guide was a question asked of one joint distribution, and
each has a direct counterpart in the code:

| Mathematics | Code |
| --- | --- |
| The joint distribution $p(\theta, y \mid x)$ | `regression(xData)` |
| A draw $(\theta, y) \sim p(\theta, y \mid x)$ | `ForwardSampler.run(key)(regression(xData))` |
| A draw $y \sim p(y \mid \theta, x)$ for fixed $\theta$ | `ForwardSampler.run(key)(observe(regression.Alpha := …, …)(regression(xData)))` |
| The log-density $\log p(\theta, y \mid x)$ at given values | `ModelScorer.run(observe(regression.Y := …, regression.Alpha := …, …)(regression(xData)))` |
| $\theta \mapsto \log p(\theta, y_\text{obs} \mid x)$, the log posterior up to a constant | `latent.logDensity`, with `latent = Latent.discover(observe(regression.Y := yData)(regression(xData)))` |
| Draws $\theta^{(s)} \sim p(\theta \mid y_\text{obs}, x)$ | `NUTS.adapt(latent, …).sample(…).samples` |
| Posterior means, standard deviations, credible intervals | `summary(chains)(…)` |
| Draws $y_\text{rep} \sim p(y_\text{rep} \mid y_\text{obs}, x)$ | `ForwardSampler.sample(key, chain)(s => observe(regression.Alpha := s.alpha, …)(regression(xData)))` |
| Prior times likelihood, $p(\theta)\, p(y \mid \theta, x)$ | `factoredRegression(xData, vaguePrior(nFeatures))`, which runs the prior, then `likelihood` |
| A part with variables of its own, e.g. a linear predictor | a model: `object mean extends Linear, Model` inside `heteroscedastic` |
