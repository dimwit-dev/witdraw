package witdraw
package repeat

import dimwit.*
import dimwit.random.Random
import dimwit.stats.*
import witdraw.inference.Latent

class MarkovSuite extends munit.FunSuite:

  override val munitTimeout = scala.concurrent.duration.Duration(300, "s")

  override def beforeAll(): Unit = dimwit.initialize()

  trait Time derives Label
  trait State derives Label

  /** A Gaussian random walk: x_0 ~ N(start, 1), x_t ~ N(x_{t-1}, 1). */
  object walk extends Model:
    object step extends Markov[Time], Model:
      object X extends Site[Tensor0[Float32]]

    def apply(n: Int, start: Float = 0f)(using ProbContext) =
      step.chain(Axis[Time] -> n)(
        first = (x = step.X ~ Normal(Tensor0(start), Tensor0(1f))),
        next = (x = step.X ~ Normal(step.prev(step.X), Tensor0(1f)))
      )

  def normalLogPdf(x: Double, mu: Double, sigma: Double): Double =
    -0.5 * math.log(2 * math.Pi) - math.log(sigma) - 0.5 * math.pow((x - mu) / sigma, 2)

  test("a chain's site is stacked along its axis, and scored as the walk by hand"):
    val path = Array(0.3f, -0.5f, 0.4f, 1.9f)
    val score = ModelScorer.run(observe(walk.step.X := Tensor1(Axis[Time]).fromArray(path))(walk(4)))
    val byHand = normalLogPdf(path(0), 0, 1) + (1 until 4).map(t => normalLogPdf(path(t), path(t - 1), 1)).sum
    assertEqualsDouble(score.item.toDouble, byHand, 1e-4)

  test("forward runs draw the walk: the first step from first, each step from the one before"):
    val n = 4
    val draws = ForwardSampler.sample(Random.Key(0), 400)(walk(n, start = 100f)).map(_.x.toArray)
    def variance(xs: Seq[Float]) =
      val m = xs.sum / xs.size
      xs.map(x => (x - m) * (x - m)).sum / xs.size
    // the first step from first: around 100, variance 1
    assertEqualsFloat(draws.map(_(0)).sum / draws.size, 100f, 0.2f)
    // each step from the one before: increments of variance 1, independent
    // steps, so the last step has variance n
    for t <- 1 until n do assertEqualsFloat(variance(draws.map(d => d(t) - d(t - 1))), 1f, 0.25f)
    assertEqualsFloat(variance(draws.map(_(n - 1))), n.toFloat, 0.8f)

  /** A discrete chain: z_0 ~ Categorical(rho), z_t ~ Categorical(gamma[z_{t-1}]). */
  object states extends Model:
    object step extends Markov[Time], Model:
      object Z extends Site[Tensor0[Int32]]

    val rho = Tensor1(Axis[State]).fromArray(Array(1f, 0f))
    val gamma = Tensor2(Axis[State], Axis[Prime[State]]).fromArray(Array(Array(0.9f, 0.1f), Array(0.3f, 0.7f)))

    def apply(n: Int)(using ProbContext) =
      step.chain(Axis[Time] -> n)(
        first = (z = step.Z ~ Categorical(Prob(rho))),
        next = (z = step.Z ~ Categorical(Prob(gamma.select(Axis[State].at(step.prev(step.Z))))))
      )

  test("a discrete chain moves with the transition probabilities"):
    val paths = ForwardSampler.sample(Random.Key(1), 50)(states(40)).map(_.z.toArray)
    assert(paths.forall(_(0) == 0), "the first step is drawn from rho")
    val pairs = paths.flatMap(p => p.indices.tail.map(t => (p(t - 1), p(t))))
    for from <- 0 to 1 do
      val fromHere = pairs.filter(_._1 == from)
      val stay = fromHere.count(_._2 == from).toFloat / fromHere.size
      assertEqualsFloat(stay, states.gamma.toArray(from)(from), 0.06f, s"staying in $from")

  test("a step may not read the previous value of a site sampled after it"):
    object late extends Model:
      object step extends Markov[Time], Model:
        object Y extends Site[Tensor0[Float32]]
        object Z extends Site[Tensor0[Float32]]
      def apply(using ProbContext) =
        step.chain(Axis[Time] -> 3)(
          first = (y = step.Y ~ Normal(0f, 1f), z = step.Z ~ Normal(0f, 1f)),
          next = (y = step.Y ~ Normal(step.prev(step.Z), Tensor0(1f)), z = step.Z ~ Normal(0f, 1f))
        )
    // raised while the steps are traced, so it comes back wrapped, with its message
    val e = intercept[Exception](ForwardSampler.run(Random.Key(2))(late.apply))
    assert(e.getMessage.contains("reads the previous value of 'late.step.Z'"), e.getMessage)

  /** Two walks in one chain, the second drawn towards the first: a_t ~
    * N(a_{t-1}, 1), b_t ~ N(b_{t-1} + a_t, 2).
    */
  object pair extends Model:
    object step extends Markov[Time], Model:
      object A extends Site[Tensor0[Float32]]
      object B extends Site[Tensor0[Float32]]

    def apply(n: Int)(using ProbContext) =
      step.chain(Axis[Time] -> n)(
        first =
          val a = step.A ~ Normal(0f, 1f)
          (a = a, b = step.B ~ Normal(a, Tensor0(2f)))
        ,
        next =
          val a = step.A ~ Normal(step.prev(step.A), Tensor0(1f))
          (a = a, b = step.B ~ Normal(step.prev(step.B) + a, Tensor0(2f)))
      )

  test("every site of a step may read its own previous value"):
    val as = Array(0.3f, -0.5f, 0.4f, 1.9f)
    val bs = Array(1.1f, 0.2f, -0.7f, 0.6f)
    def path(xs: Array[Float]) = Tensor1(Axis[Time]).fromArray(xs)
    val (r, score) = ModelScorer.runWithResult(observe(pair.step.A := path(as), pair.step.B := path(bs))(pair(4)))
    val byHand = normalLogPdf(as(0), 0, 1) + normalLogPdf(bs(0), as(0), 2) +
      (1 until 4).map(t => normalLogPdf(as(t), as(t - 1), 1) + normalLogPdf(bs(t), bs(t - 1) + as(t), 2)).sum
    assertEqualsDouble(score.item.toDouble, byHand, 1e-4)
    assertEquals(r.a.toArray.toSeq, as.toSeq)
    assertEquals(r.b.toArray.toSeq, bs.toSeq)
    // drawn forwards, too, and scored at the draw
    val draw = ForwardSampler.run(Random.Key(6))(pair(4))
    val (da, db) = (draw.a.toArray, draw.b.toArray)
    val drawScore = ModelScorer.run(observe(pair.step.A := draw.a, pair.step.B := draw.b)(pair(4)))
    val drawByHand = normalLogPdf(da(0), 0, 1) + normalLogPdf(db(0), da(0), 2) +
      (1 until 4).map(t => normalLogPdf(da(t), da(t - 1), 1) + normalLogPdf(db(t), db(t - 1) + da(t), 2)).sum
    assertEqualsDouble(drawScore.item.toDouble, drawByHand, 1e-4)

  test("first and next must sample the same sites"):
    object uneven extends Model:
      object step extends Markov[Time], Model:
        object Y extends Site[Tensor0[Float32]]
        object Z extends Site[Tensor0[Float32]]
      def apply(using ProbContext) =
        step.chain(Axis[Time] -> 3)(
          first = (y = step.Y ~ Normal(0f, 1f)),
          next = (y = step.Z ~ Normal(0f, 1f))
        )
    val e = intercept[Exception](ForwardSampler.run(Random.Key(3))(uneven.apply))
    assert(e.getMessage.contains("sample different sites"), e.getMessage)

  /** `a x = b`, by Gaussian elimination: `a` is small and well conditioned. */
  def solve(a: Array[Array[Double]], b: Array[Double]): Array[Double] =
    val n = b.length
    val m = Array.tabulate(n)(i => a(i) :+ b(i))
    for col <- 0 until n; row <- col + 1 until n do
      val f = m(row)(col) / m(col)(col)
      for k <- col to n do m(row)(k) -= f * m(col)(k)
    val x = new Array[Double](n)
    for row <- (n - 1) to 0 by -1 do
      x(row) = (m(row)(n) - (row + 1 until n).map(k => m(row)(k) * x(k)).sum) / m(row)(row)
    x

  /** A random walk observed with noise: y_t ~ N(x_t, 0.5). */
  object noisy extends Model:
    object step extends Markov[Time], Model:
      object X extends Site[Tensor0[Float32]]
      object Y extends Site[Tensor0[Float32]]

    def apply(n: Int)(using ProbContext) =
      step.chain(Axis[Time] -> n)(
        first =
          val x = step.X ~ Normal(0f, 1f)
          (x = x, y = step.Y ~ Normal(x, Tensor0(0.5f)))
        ,
        next =
          val x = step.X ~ Normal(step.prev(step.X), Tensor0(1f))
          (x = x, y = step.Y ~ Normal(x, Tensor0(0.5f)))
      )

  val ys = Array(0.5f, 1.2f, 0.4f, -0.3f, 0.8f)
  lazy val noisyLatent =
    Latent.discover(observe(noisy.step.Y := Tensor1(Axis[Time]).fromArray(ys))(noisy(ys.length)))

  test("Latent finds a chain's latent site, with all steps, and its log-density is the one by hand"):
    assertEquals(noisyLatent.sites.map(_.name), Seq("noisy.step.X"))
    val xs = Array(0.2f, 0.9f, 0.6f, 0f, 0.5f)
    val p = noisyLatent.initWith(noisy.step.X := Tensor1(Axis[Time]).fromArray(xs))
    val byHand = normalLogPdf(xs(0), 0, 1) +
      (1 until xs.length).map(t => normalLogPdf(xs(t), xs(t - 1), 1)).sum +
      xs.indices.map(t => normalLogPdf(ys(t), xs(t), 0.5)).sum
    // X is unconstrained: no Jacobian
    assertEqualsDouble(noisyLatent.logDensity(p).item.toDouble, byHand, 1e-3)

  test("NUTS samples the posterior of the path, the exact Gaussian one"):
    // prior covariance of the walk: cov(x_i, x_j) = min(i, j) + 1; the
    // posterior mean is cov (cov + 0.25 I)^-1 y
    val n = ys.length
    val cov = Array.tabulate(n, n)((i, j) => math.min(i, j) + 1.0)
    val noisyCov = Array.tabulate(n, n)((i, j) => cov(i)(j) + (if i == j then 0.25 else 0.0))
    val solved = solve(noisyCov, ys.map(_.toDouble))
    val exact = (0 until n).map(i => (0 until n).map(j => cov(i)(j) * solved(j)).sum)

    val (warmupKey, sampleKey) = Random.Key(4).split2()
    val adapted = inference.NUTS.adapt(noisyLatent, warmupKey, noisyLatent.init, numSteps = 300)
    val chain = adapted.sample(sampleKey, 600)
    assertEquals(chain.numDivergent, 0)
    val means = chain.samples.map(_.x.toArray).transpose.map(xs => xs.sum / xs.size)
    means.zip(exact).foreach((m, e) => assertEqualsDouble(m.toDouble, e, 0.15))
