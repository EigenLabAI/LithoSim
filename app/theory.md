### What is coupled to what

Seven engines, each built and validated as its own project, are advanced together.
One macro step is one wafer.

| From | To | Quantity handed over |
|---|---|---|
| source | collector | spectral power $P(\lambda)$, angular weight, pulse energies and times |
| collector | illuminator | in-band power at the intermediate focus |
| vacuum | optics | gas transmission along the beam path |
| mask | projection | complex reflected field on the reticle, clear-field reflectance |
| projection | exposure | through-focus stack of aerial images |
| stage | exposure | image displacement and focus error, sample by sample |
| source | exposure | pulse energy in every stage sample |
| ledger | thermal | power absorbed by the heated mirror |
| thermal | projection | Zernike coefficients of the wavefront error |
| exposure | resist | exposure map in units of the clear-field dose |
| resist | dose control | printed CD |

### Energy

Every element $k$ receives $P_k$ and passes $P_{k+1} = \eta_k P_k$; what it does not
pass is booked as lost to a named sink. The ledger closes when

$$P_\mathrm{laser} = P_\mathrm{wafer} + \sum_k (P_k - P_{k+1}).$$

The irradiance in the slit of width $w$ and height $h$ is $I = P_\mathrm{wafer}/(w h)$.

### Dose, scan speed and exposure time

A point on the wafer is exposed while the slit passes over it:

$$t_\mathrm{exp} = \frac{h}{v}, \qquad D = I\, t_\mathrm{exp} \;\Rightarrow\; v = \frac{I h}{D}.$$

The dose that prints the target CD sets the scan speed, hence the throughput, the
number of pulses per point $N = f_\mathrm{rep} t_\mathrm{exp}$ and the dose noise
$\sigma_D/D \approx \sigma_E / \sqrt{N}$.

### Exposure of a moving image

With image displacement $\mathbf{e}_j$, focus error $z_j$, slit weight $w_j$ and
relative pulse energy $q_j$ in stage sample $j$, the resist receives

$$E(\mathbf{x}) = \sum_j w_j\, q_j\, I(\mathbf{x} - \mathbf{e}_j;\, z_j), \qquad \sum_j w_j = 1 .$$

The shift is applied in Fourier space, $\hat I(\mathbf{k})\,e^{-i\mathbf{k}\cdot\mathbf{e}_j}$,
which is exact for a periodic tile; the focus dependence is interpolated linearly in
the stack. The moving average $\mathrm{MA} = \sum_j w_j \mathbf{e}_j$ displaces the
pattern; the moving standard deviation
$\mathrm{MSD}^2 = \sum_j w_j |\mathbf{e}_j - \mathrm{MA}|^2$ lowers the contrast of a
grating of pitch $p$ by

$$\left|\sum_j w_j\, e^{2\pi i\, e_j / p}\right| \approx \exp\!\left(-2\pi^2 \mathrm{MSD}^2 / p^2\right).$$

### Mirror heating

The mirror temperature is advanced in a reduced modal basis,

$$\dot a_m = -\frac{a_m}{\tau_m} + b_m\, P_\mathrm{abs}(t),$$

with the light on during the exposures of a wafer and off during the overhead. The
surface deformation $s(\rho,\theta)$ becomes a wavefront error $W = 2 s \cos\theta_i$,
expanded in Zernike polynomials $W = \sum_j c_j Z_j$. Piston and tilt are taken out
(the machine corrects them); the rest is handed to the projection optics. For a
material with a zero crossing of the expansion at $T_\mathrm{zc}$,
$\alpha(T) \approx \alpha'\,(T - T_\mathrm{zc})$, so the deformation is second order in
the temperature rise when the mirror sits at $T_\mathrm{zc}$.

A defocus coefficient $c_4$ moves best focus by

$$\Delta z \approx \frac{4\sqrt{3}\, c_4}{\mathrm{NA}^2}.$$

### Fixed point of a wafer with dose control

Holding the CD closes a loop inside one wafer:

$$D \to v \to t_\mathrm{exp} \to P_\mathrm{abs}(t) \to c_j \to \mathrm{CD} \to D .$$

The correction $u = \ln(D/D_0)$ is iterated with a relaxed Newton step,

$$u_{n+1} = u_n - \omega\, \frac{\mathrm{CD}(u_n) - \mathrm{CD}_\mathrm{target}}{\partial \mathrm{CD} / \partial u},$$

with the slope taken from the cold machine, $\omega$ halved whenever the residual
grows, and a flag raised when the tolerance is not met in the allowed iterations.

### Frames

Four frames (machine, mask, wafer, viewer) are related by homogeneous transforms
$\mathbf{x}_b = R\,\mathbf{x}_a + \mathbf{t}$ that carry the names of their frames and
refuse to be composed when the names do not chain. The projection images the reticle
onto the wafer with $M = 1/4$ and an inversion:

$$\mathbf{x}_\mathrm{wafer} = -\tfrac14\, \mathbf{x}_\mathrm{mask}, \qquad \Delta z_\mathrm{wafer} = \tfrac{1}{16}\, \Delta z_\mathrm{mask}.$$

### Fidelity

Every object in the 3-D view is marked *simulated* (its state comes from an engine),
*interpolated* (drawn from simulated numbers by a simple rule) or *decorative*
(there for orientation only). The beam path through the illuminator and the
projection optics is a schematic: its mirrors obey the law of reflection, but their
positions are not a lens design.
