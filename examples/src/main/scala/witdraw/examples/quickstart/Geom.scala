package witdraw.examples.quickstart

import dimwit.*
import dimwit.stats.*
import witdraw.*
import witdraw.inference.NUTS
import witdraw.inference.Summary.summary

/** Fitting a statistical shape model to landmarks whose corresponding mesh
  * points are unknown. Each landmark is a noisy observation of some point of
  * the mesh; which one is summed out inside [[NoisyPointOf]].
  */
object Geom:

  trait Coord derives Label
  trait Vertex derives Label
  // not `Latent`: that would shadow witdraw.Latent
  trait LatentDim derives Label

  /** Points and vectors in space: both are coordinate tensors, but only the
    * operations of affine geometry are allowed between them. Opaque, so they
    * cost nothing at runtime; `.tensor` and `Point3(...)` convert at the
    * boundary to sites and distributions, which work with tensors.
    */
  object geometry:
    opaque type Point3 = Tensor1[Coord, Float32]
    opaque type Vec3 = Tensor1[Coord, Float32]

    // The operations, as plain tensor arithmetic. Defined here, not in the
    // companions below, whose own `+` and `-` would shadow dimwit's.
    private type T = Tensor1[Coord, Float32]
    private def add(a: T, b: T): T = a + b
    private def sub(a: T, b: T): T = a - b
    private def scale(a: T, s: Float): T = a *! Tensor0(s)

    // The extensions live in the companions, so they are found through the
    // types, without an import that would shadow dimwit's operators.
    object Point3:
      def apply(t: Tensor1[Coord, Float32]): Point3 = t
      extension (p: Point3)
        def tensor: Tensor1[Coord, Float32] = p
        def -(q: Point3): Vec3 = sub(p, q)
        def +(v: Vec3): Point3 = add(p, v)

    object Vec3:
      def apply(t: Tensor1[Coord, Float32]): Vec3 = t
      extension (v: Vec3)
        def tensor: Tensor1[Coord, Float32] = v
        def +(w: Vec3): Vec3 = add(v, w)
        def *(s: Float): Vec3 = scale(v, s)
        def normSq: Tensor0[Float32] = v.pow(2f).sum

  import geometry.*

  case class Mesh(points: Tensor2[Vertex, Coord, Float32])

  /** mesh(alpha) = mean + Σ_c basis_c · sd_c · alpha_c, with alpha ~ N(0, I).
    */
  case class SSM(
      mean: Mesh,
      basis: Tensor3[LatentDim, Vertex, Coord, Float32],
      sd: Tensor1[LatentDim, Float32]
  ):
    def rank: Int = sd.shape(Axis[LatentDim])
    def instance(alpha: Tensor1[LatentDim, Float32]): Mesh =
      Mesh(mean.points + basis.dot(Axis[LatentDim])(alpha * sd))

  /** A noisy observation of an unknown point of `mesh`, each point equally
    * likely: p(x) = 1/N Σ_i N(x | mesh_i, sigma² I).
    */
  class NoisyPointOf(mesh: Mesh, sigma: Float)
      extends Distribution[Tuple1[Coord], Float32]:

    private val n = mesh.points.shape(Axis[Vertex])
    private val dim = mesh.points.shape(Axis[Coord])
    private val logNorm =
      dim * math.log(sigma) + 0.5 * dim * math.log(2 * math.Pi)

    /** log N(x | mesh_i, sigma² I) for every point i. */
    def perPoint(x: Point3): Tensor1[Vertex, Float32] =
      val d2 = mesh.points.vmap(Axis[Vertex])(p => (x - Point3(p)).normSq)
      d2 *! Tensor0(-0.5f / (sigma * sigma)) -! Tensor0(logNorm.toFloat)

    /** The posterior over the corresponding point, given the mesh. */
    def correspondence(x: Point3): Tensor1[Vertex, Float32] =
      perPoint(x).softmax(Axis[Vertex])

    def logProb(x: Tensor1[Coord, Float32]): Tensor0[LogProb] =
      val lp = perPoint(Point3(x))
      val m = lp.max // logSumExp, stabilised by the maximum
      LogProb(m + (lp -! m).exp.sum.log - Tensor0(math.log(n).toFloat))

    def sample(k: Key): Tensor1[Coord, Float32] =
      val (indexKey, noiseKey) = k.split2()
      val uniform =
        Categorical.fromFloat(Tensor1(Axis[Vertex] -> n).fill(1f / n))
      val point =
        Point3(mesh.points.select(Axis[Vertex].at(uniform.sample(indexKey))))
      val noise =
        Vec3(Normal.standardNormal(Shape(Axis[Coord] -> dim)).sample(noiseKey))
      (point + noise * sigma).tensor

  /** A toy shape model: a unit sphere that can be scaled along and shifted in
    * x, y and z.
    */
  def sphereSSM(n: Int): SSM =
    // Fibonacci sphere: n points spread evenly over the unit sphere
    val golden = math.Pi * (3 - math.sqrt(5))
    val pts = Array.tabulate(n) { i =>
      val y = 1 - 2 * (i + 0.5) / n
      val r = math.sqrt(1 - y * y)
      val phi = golden * i
      Array(r * math.cos(phi), y, r * math.sin(phi)).map(_.toFloat)
    }
    val rank = 6
    // components 0-2: scale coordinate d; components 3-5: shift coordinate d
    val basis = Array.tabulate(rank, n, 3) { (c, i, d) =>
      if c < 3 then (if d == c then pts(i)(d) else 0f)
      else if d == c - 3 then 1f
      else 0f
    }
    SSM(
      mean = Mesh(Tensor2(Axis[Vertex], Axis[Coord]).fromArray(pts)),
      basis = Tensor(
        Shape3(Axis[LatentDim] -> rank, Axis[Vertex] -> n, Axis[Coord] -> 3)
      ).fromArray(basis.flatten.flatten),
      sd = Tensor1(Axis[LatentDim]).fromArray(
        Array(0.3f, 0.3f, 0.3f, 0.5f, 0.5f, 0.5f)
      )
    )

  val ssm: SSM = sphereSSM(200)
  val sigma = 0.05f

  /** The shape model: a shape from the SSM, and two landmarks observed on it
    * with noise.
    */
  object shapeModel extends Model:
    object Alpha extends Site[Tensor1[LatentDim, Float32]]
    object Lm1 extends Site[Tensor1[Coord, Float32]]
    object Lm2 extends Site[Tensor1[Coord, Float32]]

    def apply()(using ProbContext) =
      val alphaShape = Tensor1(Axis[LatentDim] -> ssm.rank)
      val alpha = Alpha ~ Normal(alphaShape.fill(0f), alphaShape.fill(1f))
      val mesh = ssm.instance(alpha)
      val lm1 = Lm1 ~ NoisyPointOf(mesh, sigma)
      val lm2 = Lm2 ~ NoisyPointOf(mesh, sigma)
      (alpha = alpha, mesh = mesh, lm1 = lm1, lm2 = lm2)

  @main
  def runGeom(): Unit =
    dimwit.initialize()

    val Seq(priorKey, dataKey, nutsKey) = Key(32).split(3)

    val priorMeshes = ForwardSampler.sample(priorKey, 5)(shapeModel())
    // one result per draw, each with its Mesh; the points of all draws,
    // stacked, are a Tensor3[Draw, Vertex, Coord, Float32]
    val xs = priorMeshes.map(_.mesh.points).stacked.select(Axis[Coord].at(0))
    println("Prior draws, extent of the mesh along x:")
    println(s"  min: ${xs.min(Axis[Vertex])}")
    println(s"  max: ${xs.max(Axis[Vertex])}")

    // Simulated data: two landmarks on a mesh with known coefficients.
    val alphaTrue = Tensor1(Axis[LatentDim]).fromArray(
      Array(1f, -1f, 0.5f, 1f, 0f, -1f)
    )
    val data =
      ForwardSampler.run(dataKey):
        observe(shapeModel.Alpha := alphaTrue):
          shapeModel()
    println(s"landmarks: ${data.lm1}, ${data.lm2}")
    val logJointTrue = ModelScorer.run:
      observe(
        shapeModel.Alpha := alphaTrue,
        shapeModel.Lm1 := data.lm1,
        shapeModel.Lm2 := data.lm2
      ):
        shapeModel()
    println(f"log p(alpha_true, landmarks) = ${logJointTrue.item}%.6f")

    val latent = Latent.discover:
      observe(shapeModel.Lm1 := data.lm1, shapeModel.Lm2 := data.lm2):
        shapeModel()
    println(s"Latent sites: ${latent.sites.map(_.name).mkString(", ")}")

    val (warmupKey, sampleKey) = nutsKey.split2()
    val adapted = NUTS.adapt(latent, warmupKey, latent.init, numSteps = 500)
    val chain = adapted.sample(sampleKey, 1000)

    println(summary(Seq(chain))(s => (alpha = s.alpha)))
    println(s"true alpha: $alphaTrue")
    println(s"divergences: ${chain.numDivergent}")

    // Which mesh point does landmark 1 correspond to, at the last draw?
    val last = chain.samples.last
    val corr = NoisyPointOf(last.mesh, sigma).correspondence(Point3(data.lm1))
    println(
      f"landmark 1: most likely point ${corr.argmax(Axis[Vertex]).item}, " +
        f"probability ${corr.max.item}%.2f"
    )
