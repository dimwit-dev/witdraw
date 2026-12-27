package witdraw.examples.rethinking

import dimwit.*
import dimwit.tensor.Labels
import io.github.quafadas.table.*
import scala.NamedTuple.{Names, DropNames}
import dimwit.stats.HalfCauchy
import witdraw.{Draw, Model, Site, stacked}
import dimwit.stats.Normal
import dimwit.stats.MVNormal
import dimwit.stats.Bernoulli
import witdraw.ForwardSampler
import witdraw.distributions.LKJ
import witdraw.ProbContext
import witdraw.observe
import witdraw.inference.{Latent, NUTS}
import witdraw.repeat.{ItemContext, Plate}
import dimwit.jax.Jax

object AdmissionEx:

  trait Case derives Label // one application
  trait Dept derives Label // a department
  trait AB derives Label // the intercept (0) and the slope for male (1)

  /** McElreath's varying intercepts and slopes model of the admissions:
    * logit p = alphaDept + betaDept * male, where the pairs
    * (alphaDept, betaDept) are bivariate normal around (alpha, beta).
    */
  object admissions extends Model:
    object Alpha extends Site[Tensor0[Float32]] // the mean of the intercepts
    object Beta extends Site[Tensor0[Float32]] // the mean of the slopes
    object Sigma
        extends Site[
          Tensor1[AB, Float32]
        ] // the spread of the intercepts and of the slopes
    object R
        extends Site[
          Tensor2[AB, Prime[AB], Float32]
        ] // the correlation of intercept and slope
    object Admission extends Site[Tensor1[Case, Bool]]

    /** One department: its intercept and slope, a pair drawn from the
      * bivariate normal of all departments. The plate repeats it for every
      * department, independently given the mean and covariance; seen from
      * outside, `InterceptSlope` has a value for each, a Tensor2[Dept, AB].
      */
    object dept extends Plate[Dept], Model:
      object InterceptSlope extends Site[Tensor1[AB, Float32]]

      def apply(mu: Tensor1[AB, Float32], cov: Tensor2[AB, Prime[AB], Float32])(using ItemContext) =
        (interceptSlope = InterceptSlope ~ MVNormal(mu, cov))

    /** The admissions of the applications: `male` is 1 for a male applicant,
      * 0 otherwise, and `deptIndex` the department of each, out of `nDepts`.
      */
    def apply(
        male: Tensor1[Case, Float32],
        deptIndex: Seq[Int],
        nDepts: Int
    )(using ProbContext) =
      val alpha = Alpha ~ Normal(0f, 10f)
      val beta = Beta ~ Normal(0f, 1f)
      val sigma = Sigma ~ HalfCauchy(
        Tensor1(Axis[AB] -> 2).fill(0f),
        Tensor1(Axis[AB] -> 2).fill(2f)
      )
      val r = R ~ LKJ(Tensor0(2f), Shape(Axis[AB] -> 2, Axis[Prime[AB]] -> 2))

      val muAB = stack(Seq(alpha, beta), Axis[AB])
      val covAB = sigma.outerProduct(sigma) * r
      val abPerDept = dept.repeat(Axis[Dept] -> nDepts)(dept(muAB, covAB)).interceptSlope

      val alphaDeptValues = abPerDept.select(Axis[AB].at(0))
      val betaDeptValues = abPerDept.select(Axis[AB].at(1))

      val alphaPerCase: Tensor1[Case, Float32] =
        alphaDeptValues.relabelTo(Axis[Case]).select(Axis[Case].at(deptIndex))
      val betaPerCase: Tensor1[Case, Float32] =
        betaDeptValues.relabelTo(Axis[Case]).select(Axis[Case].at(deptIndex))
      val admissionProb =
        Prob(Tensor.sigmoid(alphaPerCase + betaPerCase * male))
      val admission = Admission ~ Bernoulli(admissionProb)
      (alpha = alpha, beta = beta, sigma = sigma, r = r, deptAB = abPerDept)

  @main
  def admission(): Unit =
    import admissions.Admission
    dimwit.initialize()

    type UcbAdmit = (
        rownames: Int,
        Admit: String,
        Gender: String,
        Dept: String,
        Freq: Int
    )

    val df = CSV
      .fromTyped[Names[UcbAdmit], DropNames[UcbAdmit]](
        os.pwd / "data" / "ucbadmit.csv"
      )
      .toVector
    val dfCleaned = df
      .map(row =>
        (
          Admit = if row.Admit == "Admitted" then 1 else 0,
          Gender = if row.Gender == "Male" then 1 else 0,
          Dept = row.Dept match
            case "A" => 0
            case "B" => 1
            case "C" => 2
            case "D" => 3
            case "E" => 4
            case "F" => 5
          ,
          Freq = row.Freq
        )
      )
      .toColumnOriented

    // Each row counts the applications with one outcome, gender and
    // department; expand them into one case per application.
    val rows = dfCleaned.Freq.toArray.indices.flatMap: i =>
      Seq.fill(dfCleaned.Freq.toArray(i))(i)
    def perCase(col: Array[Int]): Seq[Int] = rows.map(col)
    val admitted = perCase(dfCleaned.Admit.toArray)
    val isMale = perCase(dfCleaned.Gender.toArray)
    val deptIndex = perCase(dfCleaned.Dept.toArray)
    val depts = Seq("A", "B", "C", "D", "E", "F")
    val nDepts = depts.size
    println(s"${rows.size} applications in ${nDepts} departments")

    val admission = Tensor1(Axis[Case]).fromArray(admitted.map(_ == 1).toArray)
    val male = Tensor1(Axis[Case]).fromArray(isMale.map(_.toFloat).toArray)

    // The latent sites are Alpha, Beta, Sigma, R and dept.InterceptSlope; the
    // intercepts and slopes per department are its columns. Latent reads the
    // supports off the distributions: the spreads (HalfCauchy) are sampled on
    // the log scale, and R (LKJ) through the correlation bijector, so it stays
    // a correlation matrix.
    val posterior = Latent.discover:
      observe(Admission := admission)(admissions(male, deptIndex, nDepts))
    println(s"latent sites: ${posterior.sites.map(_.name).mkString(", ")}")

    val numWarmup = 1000
    val nSamples = 1000
    // The warmup tunes the step size and the mass matrix.
    val (warmupKey, sampleKey) = Key(42).split2()
    val adapted =
      NUTS.adapt(posterior, warmupKey, posterior.init, numSteps = numWarmup)
    println(f"NUTS adapted step size: ${adapted.stepSize}%.3f")
    val chain = adapted.sample(sampleKey, nSamples)
    println(s"NUTS divergences: ${chain.numDivergent} / $nSamples")
    // the model's results at all draws, stacked field by field along Draw
    val samples = chain.samples.stacked

    def summary[T <: Tuple: Labels](draws: Tensor[Draw *: T, Float32]) =
      (draws.mean(Axis[Draw]), draws.std(Axis[Draw]))

    val (alphaMean, alphaSd) = summary(samples.alpha)
    val (betaMean, betaSd) = summary(samples.beta)
    val (sigmaMean, _) = summary(samples.sigma)
    val (rMean, _) = summary(samples.r)
    val (deptMean, deptSd) = summary(samples.deptAB)
    println(f"alpha: mean ${alphaMean.item}%6.2f  sd ${alphaSd.item}%5.2f")
    println(f"beta:  mean ${betaMean.item}%6.2f  sd ${betaSd.item}%5.2f")
    println(s"sigma (intercept, slope): $sigmaMean")
    println(
      f"correlation of intercept and slope: ${rMean(Axis[AB].at(0))(Axis[Prime[AB]].at(1)).item}%.2f"
    )
    println("per department   intercept        slope for male")
    for (dept, d) <- depts.zipWithIndex do
      def at(m: Tensor2[Dept, AB, Float32], ab: Int) =
        m(Axis[Dept].at(d))(Axis[AB].at(ab)).item
      println(
        f"  $dept             ${at(deptMean, 0)}%6.2f (sd ${at(deptSd, 0)}%4.2f)   ${at(deptMean, 1)}%6.2f (sd ${at(deptSd, 1)}%4.2f)"
      )
