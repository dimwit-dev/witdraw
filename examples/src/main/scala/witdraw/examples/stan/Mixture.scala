package witdraw.examples.stan

import dimwit.*
import dimwit.stats.*
import witdraw.*
import witdraw.distributions.Ordered
import witdraw.inference.{Latent, NUTS}
import witdraw.repeat.{ItemContext, Plate}
import witdraw.marginal.{marginalize, sampleLast}

/** Univariate Gaussian mixture with `K` components, ported from the Stan
  * reference model:
  *
  * {{{
  * data {
  *   int<lower=1> K;   int<lower=1> N;   real y[N];
  * }
  * parameters {
  *   simplex[K] theta;            // mixing proportions
  *   ordered[K] mu;               // component locations
  *   vector<lower=0>[K] sigma;    // component scales
  * }
  * model {
  *   vector[K] log_theta = log(theta);
  *   sigma ~ lognormal(0, 2);
  *   mu ~ normal(0, 10);
  *   for (n in 1:N) {
  *     vector[K] lps = log_theta;
  *     for (k in 1:K) lps[k] += normal_lpdf(y[n] | mu[k], sigma[k]);
  *     target += log_sum_exp(lps);
  *   }
  * }
  * }}}
  *
  * Stan cannot sample the component of each point, which is discrete, so its
  * model sums it out by hand, with `log_sum_exp`. Here the model says how the
  * data arise: each point picks a component `z ~ Categorical(theta)`, and is
  * drawn from it, `y ~ Normal(mu[z], sigma[z])`, one point per item of the
  * plate `point`. Summing the components out is a choice of inference, made
  * outside the model with [[witdraw.marginal.marginalize]]: NUTS then samples the same
  * marginal posterior of `theta`, `mu` and `sigma` as Stan. Afterwards,
  * [[witdraw.marginal.sampleLast]] draws a component for every point, at every draw.
  *
  * Stan has no explicit prior on `theta`, so it gets the implicit uniform
  * (`Dirichlet(1,...,1)`) prior over the simplex. `sigma ~ lognormal(0, 2)` is
  * a small [[LogNormal]] defined here (dimwit has no built-in). `mu` is
  * ordered, which makes the components identifiable (no label switching): it
  * is `k` draws from `normal(0, 10)`, sorted, i.e. [[Ordered]].
  */
object Mixture:

  trait Comp derives Label // k = 1..K mixture components
  trait Data derives Label // n = 1..N observations

  /** Values of the three parameters, e.g. the true values to simulate from. */
  type MixtureParams = (
      theta: Tensor1[Comp, Float32],
      mu: Tensor1[Comp, Float32],
      sigma: Tensor1[Comp, Float32]
  )

  /** `lognormal(muLog, sigmaLog)`: `log x ~ Normal(muLog, sigmaLog)`. */
  class LogNormal[T <: Tuple: Labels](
      muLog: Tensor[T, Float32],
      sigmaLog: Tensor[T, Float32]
  ) extends IndependentDistribution[T, Float32]:
    private val normal = Normal(muLog, sigmaLog)
    override def elementWiseLogProb(x: Tensor[T, Float32]): Tensor[T, LogProb] =
      LogProb(normal.elementWiseLogProb(x.log).asFloat - x.log)
    override def sample(key: Key): Tensor[T, Float32] = normal.sample(key).exp
    def zeros: Tensor[T, Float32] = Tensor.like(muLog).fill(0f)

  object LogNormal:
    /** Positive values, so `Latent` samples a LogNormal site on the log scale.
      */
    given [T <: Tuple]: SupportOf[LogNormal[T], T, Float32] =
      d => Support.GreaterThan(d.zeros)

  // -- the model --------------------------------------------------------

  /** The mixture model: priors on theta, mu and sigma, and for every point its
    * component and its value.
    */
  object mixture extends Model:
    object Theta extends Site[Tensor1[Comp, Float32]] // mixing proportions (simplex)
    object Mu extends Site[Tensor1[Comp, Float32]] // component locations
    object Sigma extends Site[Tensor1[Comp, Float32]] // component scales (> 0)

    /** One data point: its component, and its value drawn from it. */
    object point extends Plate[Data], Model:
      object Z extends Site[Tensor0[Int32]] // the component of the point
      object Y extends Site[Tensor0[Float32]] // the observation

      def apply(theta: Tensor1[Comp, Float32], mu: Tensor1[Comp, Float32], sigma: Tensor1[Comp, Float32])(using
          ItemContext
      ) =
        val z = Z ~ Categorical(Prob(theta))
        val y = Y ~ Normal(mu.select(Axis[Comp].at(z)), sigma.select(Axis[Comp].at(z)))
        (z = z, y = y)

    /** The model over `k` components and `n` observations. */
    def apply(k: Int, n: Int)(using ProbContext) =
      val theta = Theta ~ Dirichlet(Tensor1(Axis[Comp] -> k).fill(1f))
      val mu = Mu ~ Ordered(Normal(0f, 10f), Axis[Comp] -> k)
      val sigma = Sigma ~ LogNormal(Tensor1(Axis[Comp] -> k).fill(0f), Tensor1(Axis[Comp] -> k).fill(2f))
      val points = point.repeat(Axis[Data] -> n)(point(theta, mu, sigma))
      (theta = theta, mu = mu, sigma = sigma, z = points.z, y = points.y)

    /** The model conditioned on an observed sample (`k` = number of components).
      */
    def observed(y: Tensor1[Data, Float32], k: Int)(using ProbContext) =
      observe(point.Y := y)(apply(k, y.shape(Axis[Data])))

    /** The latent sites of the model observed on `y`, with the component of
      * every point summed out. `Latent` reads the constraints of the Stan
      * model off the distributions: `theta` on the simplex (Dirichlet),
      * `sigma` positive (LogNormal), `mu` increasing (Ordered).
      */
    def latent(y: Tensor1[Data, Float32], k: Int) =
      Latent.discover(marginalize(point.Z)(observed(y, k)))

    /** Draw parameters from their priors and simulate `n` points from a
      * `k`-component mixture.
      */
    def generate(k: Int, n: Int)(
        key: Key
    ): (params: MixtureParams, path: Tensor1[Data, Float32]) =
      val r = ForwardSampler.run(key)(apply(k, n))
      (
        params = (theta = r.theta, mu = r.mu, sigma = r.sigma),
        path = r.y
      )

    /** Simulate `n` points for fixed parameters: their components and
      * values.
      */
    def simulate(params: MixtureParams, n: Int)(
        key: Key
    ): (z: Tensor1[Data, Int32], y: Tensor1[Data, Float32]) =
      val k = params.theta.shape(Axis[Comp])
      val r = ForwardSampler.run(key):
        observe(Theta := params.theta, Mu := params.mu, Sigma := params.sigma)(apply(k, n))
      (z = r.z, y = r.y)

  // -- runnable example ----------------------------------------------

  @main
  def mixtureExample(): Unit =
    import mixture.{Mu, Sigma, Theta}
    dimwit.initialize()

    // A well-separated two-component mixture (mu ordered, as Stan requires).
    val params: MixtureParams = (
      theta = Tensor1(Axis[Comp] -> 2).fromArray(Array(0.7f, 0.3f)),
      mu = Tensor1(Axis[Comp] -> 2).fromArray(Array(-3f, 3f)),
      sigma = Tensor1(Axis[Comp] -> 2).fromArray(Array(0.5f, 1.0f))
    )

    val truth = mixture.simulate(params, n = 80)(Key(1L))

    val posterior = mixture.latent(truth.y, k = 2)
    println(s"latent sites: ${posterior.sites.map(_.name).mkString(", ")}")

    val atTruth = posterior.initWith(
      Theta := params.theta,
      Mu := params.mu,
      Sigma := params.sigma
    )
    println(
      f"joint log-density (marginal + priors) at the true parameters = ${posterior.modelLogDensity(atTruth).item}%.3f"
    )

    // The warmup tunes the step size and the mass matrix.
    val (warmupKey, sampleKey) = Key(3L).split2()
    val t0 = System.nanoTime()
    val adapted = NUTS.adapt(posterior, warmupKey, posterior.init, numSteps = 500)
    println(f"NUTS adapted step size: ${adapted.stepSize}%.3f")
    val chain = adapted.sample(sampleKey, 1000)
    println(
      f"NUTS divergences: ${chain.numDivergent} / ${chain.size}, ${(System.nanoTime() - t0) / 1e9}%.1f s"
    )
    // the model's results at all draws, with the components drawn from their
    // posterior: keep them, each one runs the model
    val draws = chain.samplesOf(Key(4L), sampleLast(mixture.point.Z)(mixture.observed(truth.y, k = 2)))
    val samples = draws.stacked

    println(s"theta: ${samples.theta.mean(Axis[Draw])}   (true ${params.theta})")
    println(s"mu:    ${samples.mu.mean(Axis[Draw])}   (true ${params.mu})")
    println(s"sigma: ${samples.sigma.mean(Axis[Draw])}   (true ${params.sigma})")

    // every draw holds a component for every point, drawn from its
    // posterior: how often a point is in a component is the probability
    val components = draws.map(_.z.toArray)
    val trueComponents = truth.z.toArray
    val ys = truth.y.toArray
    val inFirst = trueComponents.indices.map(i => components.count(_(i) == 0).toFloat / components.size)
    val mostProbable = inFirst.map(p => if p >= 0.5f then 0 else 1)
    val agree = mostProbable.zip(trueComponents).count(_ == _)
    println(s"the most probable component is the true one for $agree of ${ys.length} points")
    val uncertain = inFirst.indices.filter(i => inFirst(i) > 0.01f && inFirst(i) < 0.99f)
    if uncertain.isEmpty then println("every point is in one component with probability over 0.99")
    else
      println("the points whose component is uncertain:")
      for i <- uncertain.sortBy(i => math.abs(inFirst(i) - 0.5f)) do
        println(f"  y = ${ys(i)}%6.2f: component 0 with probability ${inFirst(i)}%.2f (true component ${trueComponents(i)})")
