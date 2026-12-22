// The CPU free-flight step loop of hover.launch (Drive.step + the launch cradle + runtime.aero + runtime.wing_pitch) in C:
// the same arithmetic in the same order, without ~200 us of Python per step. hover/fast.py builds and calls it;
// tests/test_hover_fast.py holds it to the Python reference.
#include <math.h>
#include <string.h>
#include <mujoco/mujoco.h>

enum { NB = 16, NK = 8, NCOL = 23 };

typedef struct {
  // model addresses
  int nb, substep, K, af, qadr, vadr, lwing, chord34, strings, box[2];         // box: the payload's geoms, -1 = none
  int root[2], wbody[2], blade[2 * NB], pq[2], pd[2], crank[4];
  // aero + pitch hinge
  double cda, v_hover, induced, clear[2];                                   // body drag, downwash; wing clearances (records)
  double len, root_off, rho, chord[NB], xrot[NB], par[13], pc[2], up, dn, kup, kdn, pdamp;
  // drive
  double w0, om, kphi, a[4 * NK], b[4 * NK], phi, Ldes[4];             // w0, om: at the design rate, times G
  double G0, G1, dd[4], da[4 * NK], db[4 * NK], phi0, phi_end;          // vectored drive (launch.Drive.rate); G0 = G1 and dd = da = db = 0 if not
  // held aero state
  long long counter;
  double lift[2];
  // cradle (on = 1)
  int on, nbuf, acc_from, bad;
  double kp, kd, ki, kr, krd, kri, com0[3], q0[4], v[3], wrench[6];
} Fast;

static void cross(double *r, const double *a, const double *b) {
  r[0] = a[1] * b[2] - a[2] * b[1]; r[1] = a[2] * b[0] - a[0] * b[2]; r[2] = a[0] * b[1] - a[1] * b[0];
}

// runtime.aero.aerodynamics with the accelerations capped to 0 (the default, quasi-steady model)
static void strip(const Fast *f, int side, int i, const double *w, const double *vh, double *F, double *T) {
  const double S = side ? 1.0 : -1.0, sFik = side ? -1.0 : 1.0;      // lift, rot, cof signs are all S
  const double *p = f->par, c = f->chord[i], xr = f->xrot[i], rho = f->rho, dr = f->len / f->nb;
  const double wsum = w[1], k0 = 0.5 * rho * wsum * fabs(wsum) * dr * p[8], u0 = xr, u1 = xr - 1;
  const double Fik = sFik * k0 * c * c * c * (u0 * u0 * fabs(u0) - u1 * u1 * fabs(u1)) / 3;
  const double Tik = -k0 * c * c * c * c * (u0 * u0 * u0 * fabs(u0) - u1 * u1 * u1 * fabs(u1)) / 4;
  const double rle = -(f->root_off + (i + 0.5) / f->nb * f->len), st[3] = {0, rle, 0};
  double v[3]; cross(v, w, st);
  v[0] += vh[0]; v[2] += vh[2]; v[1] = 0;
  const int c34 = f->chord34;
  if (c34) v[0] += w[1] * S * (xr - ((v[2] == 0 || (v[2] > 0) == (S > 0)) ? 0.75 : 0.25)) * c;
  const double n = sqrt(v[0] * v[0] + v[2] * v[2]);
  double dx = 0, dz = 0, al = 0;
  if (n != 0) { dx = v[0] / n; dz = v[2] / n; al = atan2(fabs(dx), fabs(dz)); }
  const double ls = v[0] >= 0 ? 1.0 : -1.0, cs = v[2] == 0 ? S : (v[2] > 0 ? 1.0 : -1.0);
  // lift direction = cs * Ry(-ls * pi/2) dir: x' = -ls * z, z' = ls * x
  const double lx = cs * -ls * dz, lz = cs * ls * dx, deg = al * 180 / mjPI, q = 0.5 * rho * n * n, A = c * dr;
  const double CD = p[0] - p[1] * cos((p[2] * deg - p[3]) * mjPI / 180), CL = p[4] + p[5] * sin((p[6] * deg - p[7]) * mjPI / 180);
  const double tx = q * A * (CL * lx - CD * dx), tz = q * A * (CL * lz - CD * dz);
  const int lead = cs == S;
  const double xc = p[11] * al / mjPI + p[12];
  double rc = xr - (lead ? xc : 1 - xc);
  rc = fmin(fmax(rc, xr - 1), xr) * c;
  const double Frot = c34 ? 0 : p[10] * dr * rho * mjPI * ((lead ? 0.75 : 0.25) - xr) * c * c * w[1] * n;
  F[0] = tx + S * Frot + (c34 ? 0 : Fik); F[1] = 0; F[2] = tz;
  T[0] = 0; T[1] = S * rc * tx + Tik; T[2] = 0;
}

static void wing(const mjModel *m, mjData *d, Fast *f, int s, double w_air, double *qfrc, double *jp, double *jr) {
  double wg[3] = {0}, vg[3] = {0}, w[3], v[3], F[3], T[3], Fw[3], Tw[3];
  const double *R = d->site_xmat + 9 * f->root[s];
  mj_jacSite(m, d, jp, jr, f->root[s]);
  for (int r = 0; r < 3; r++)
    for (int k = 0; k < m->nv; k++) { wg[r] += jr[r * m->nv + k] * d->qvel[k]; vg[r] += jp[r * m->nv + k] * d->qvel[k]; }
  vg[2] += w_air;
  mju_mulMatTVec3(w, R, wg); mju_mulMatTVec3(v, R, vg);
  f->lift[s] = 0;
  for (int i = 0; i < f->nb; i++) {
    strip(f, s, i, w, v, F, T);
    mju_mulMatVec3(Fw, R, F); mju_mulMatVec3(Tw, R, T);
    mj_applyFT(m, d, Fw, Tw, d->site_xpos + 3 * f->blade[s * NB + i], f->wbody[s], qfrc);
    f->lift[s] += Fw[2];
  }
}

// Smallest signed distance of the wing outline (each strip's two edges, the root's and the tip's) to the body midplane, clear[0], and to the
// payload box, clear[1]: negative = the wing passes through the other wing's half / the battery.
static void clearance(const mjModel *m, const mjData *d, Fast *f) {
  const double *Ra = d->xmat + 9 * f->af, *o = d->xpos + 3 * f->af;
  f->clear[0] = f->clear[1] = 1;
  for (int s = 0; s < 2; s++)
    for (int i = 0; i < 2 * f->nb + 4; i++) {                             // span stations: root, strip centres, tip; two edges each
      const int k = i / 2 - 1, j = k < 0 ? 0 : k < f->nb ? k : f->nb - 1;
      const double at = k < 0 ? 0 : k < f->nb ? (k + 0.5) / f->nb : 1, S = s ? 1.0 : -1.0;
      const double l[3] = {0, -(f->root_off + at * f->len), S * (f->xrot[j] - i % 2) * f->chord[j]};
      double p[3], q[3];
      mju_mulMatVec3(p, d->site_xmat + 9 * f->root[s], l); mju_addTo3(p, d->site_xpos + 3 * f->root[s]);
      f->clear[0] = fmin(f->clear[0], (s ? -1 : 1) * (Ra[1] * (p[0] - o[0]) + Ra[4] * (p[1] - o[1]) + Ra[7] * (p[2] - o[2])));
      for (int b = 0; b < 2; b++) {
        if (f->box[b] < 0) continue;
        double g[3], r = 0, in = -1;
        mju_sub3(g, p, d->geom_xpos + 3 * f->box[b]); mju_mulMatTVec3(q, d->geom_xmat + 9 * f->box[b], g);
        for (int k = 0; k < 3; k++) { const double e = fabs(q[k]) - m->geom_size[3 * f->box[b] + k]; r += e > 0 ? e * e : 0; in = fmax(in, e); }
        f->clear[1] = fmin(f->clear[1], r > 0 ? sqrt(r) : in);
      }
    }
}

static void strobe(const Fast *f, const mjData *d, double *s) {
  const double *com = d->subtree_com, *R = d->xmat + 9 * f->af, *qv = d->qvel + f->vadr;
  double qc[4], qe[4], r[3], c[3];
  mju_mulMatVec3(s + 9, R, qv + 3);
  mju_negQuat(qc, f->q0); mju_mulQuat(qe, d->xquat + 4 * f->af, qc);
  const double sg = qe[0] >= 0 ? 2.0 : -2.0;
  for (int k = 0; k < 3; k++) { s[k] = com[k] - f->com0[k]; s[3 + k] = sg * qe[1 + k]; r[k] = com[k] - d->qpos[f->qadr + k]; }
  cross(c, s + 9, r);
  for (int k = 0; k < 3; k++) s[6 + k] = qv[k] + c[k];
}

// Advance n steps. qfrc: the held aero generalized force (nv). buf: nbuf x 12 scratch (cradle only). rec: n x NCOL.
// Returns the steps done (< n: phase phi_end reached, or f->bad = 1: the state went non-finite).
int fast_run(const mjModel *m, mjData *d, Fast *f, int n, double *qfrc, double *buf, double *rec) {
  mj_markStack(d);
  double *jp = mj_stackAllocNum(d, 3 * m->nv), *jr = mj_stackAllocNum(d, 3 * m->nv);
  const double dt = m->opt.timestep;
  double sum[12] = {0}, iE[6] = {0}, w[4];
  int i = 0;
  clearance(m, d, f);
  for (; i < n && !(f->phi_end > 0 && f->phi >= f->phi_end); i++) {
    double F[3] = {0}, T[3] = {0};
    if (f->on) {
      double s[12], av[12], arm[3], c[3];
      strobe(f, d, s);
      for (int k = 0; k < 3; k++) { s[k] -= f->v[k] * (i * dt); s[6 + k] -= f->v[k]; }
      double *slot = buf + 12 * (i % f->nbuf);
      const int nb = i < f->nbuf ? i + 1 : f->nbuf;
      for (int k = 0; k < 12; k++) { sum[k] += s[k] - (i >= f->nbuf ? slot[k] : 0); slot[k] = s[k]; av[k] = sum[k] / nb; }
      for (int k = 0; k < 6; k++) iE[k] += av[k] * dt;
      for (int k = 0; k < 3; k++) {
        F[k] = -f->kp * av[k] - f->kd * av[6 + k] - f->ki * iE[k];
        T[k] = -f->kr * av[3 + k] - f->krd * av[9 + k] - f->kri * iE[3 + k];
        arm[k] = d->subtree_com[k] - d->xipos[3 * f->af + k];
      }
      cross(c, arm, F);
      for (int k = 0; k < 3; k++) { d->xfrc_applied[6 * f->af + k] = F[k]; d->xfrc_applied[6 * f->af + 3 + k] = T[k] + c[k]; }
    }
    mju_zero(d->ctrl, m->nu);
    const double tau = f->phi - f->phi0, in = tau < 2 * mjPI;
    const double G = in ? f->G0 + (f->G1 - f->G0) * (1 - cos(tau / 2)) / 2 : f->G1, ease = in ? (1 - cos(tau)) / (2 * mjPI) : 0;
    const double old = in ? (1 + cos(tau / 2)) / 2 : 0;                 // weight of the last wingbeat's harmonics
    for (int j = 0; j < 4; j++) {
      double h = 0;
      for (int k = 0; k < f->K; k++) h += (f->a[j * NK + k] - old * f->da[j * NK + k]) * cos((k + 1) * f->phi) + (f->b[j * NK + k] - old * f->db[j * NK + k]) * sin((k + 1) * f->phi);
      w[j] = f->w0 * G * (1 + f->dd[j] * ease + h);
      d->ctrl[f->crank[j]] = w[j] + f->kphi * (f->Ldes[j] - d->actuator_length[f->crank[j]]);
    }
    if (f->counter % f->substep == 0) {
      mj_kinematics(m, d); mj_comPos(m, d);
      mju_zero(qfrc, m->nv);
      double w_air = 0;
      if (f->cda || f->v_hover) {
        double v[3], D[3], O[3] = {0};
        const double *com = d->subtree_com + 3 * f->af;                   // the airframe body itself is massless
        mj_jac(m, d, jp, NULL, com, f->af); mju_mulMatVec(v, jp, d->qvel, 3, m->nv);
        const double V2 = mju_dot3(v, v), vh = f->v_hover;
        w_air = f->induced * sqrt(sqrt(V2 * V2 / 4 + vh * vh * vh * vh) - V2 / 2);
        mju_scl3(D, v, -0.5 * f->rho * f->cda * sqrt(V2));
        mj_applyFT(m, d, D, O, com, f->af, qfrc);
      }
      wing(m, d, f, 0, w_air, qfrc, jp, jr); wing(m, d, f, 1, w_air, qfrc, jp, jr);
      clearance(m, d, f);
    }
    f->counter++;
    mju_copy(d->qfrc_applied, qfrc, m->nv);
    for (int j = 0; j < 2; j++) {
      const double dev = d->qpos[f->pq[j]] - f->pc[j], ex = fabs(dev) - (dev >= 0 ? f->up : f->dn);
      double tq = -f->pdamp * d->qvel[f->pd[j]];
      if (ex > 0) tq -= (dev >= 0 ? f->kup : f->kdn) * ex * (dev > 0 ? 1.0 : -1.0);
      d->qfrc_applied[f->pd[j]] += tq;
    }
    double P_push = 0;                                  // runtime.sim.tendon_push: what a string cannot carry
    for (int t = 0; f->strings && t < m->ntendon; t++) {
      const double e = d->ten_length[t] - m->tendon_lengthspring[2 * t + 1], fo = m->tendon_stiffness[t] * fmax(e, 0) + m->tendon_damping[t] * d->ten_velocity[t];
      const double push = e > 0 ? fmin(fo, 0) : fo;
      for (int k = m->ten_J_rowadr[t]; k < m->ten_J_rowadr[t] + m->ten_J_rownnz[t]; k++) d->qfrc_applied[m->ten_J_colind[k]] += d->ten_J[k] * push;
      P_push += push * d->ten_velocity[t];
    }
    mj_step(m, d);
    for (int j = 0; j < 4; j++) f->Ldes[j] += w[j] * dt;
    f->phi += f->om * G * dt;

    // record: net / positive crank power, peak |crank torque|, damper and applied power, lift, body rate (world), stroke
    // azimuth, L / R pitch, 4 crank torques, 4 crank speeds, largest tendon tension, wing clearance to the midplane and the payload
    double *r = rec + (long)NCOL * i, span[3];
    r[0] = r[1] = r[2] = r[20] = 0;
    for (int j = 0; j < 4; j++) {
      const double fo = d->actuator_force[f->crank[j]], ve = d->actuator_velocity[f->crank[j]];
      r[0] += fo * ve; r[1] += fmax(fo * ve, 0); r[2] = fmax(r[2], fabs(fo)); r[12 + j] = fo; r[16 + j] = ve;
    }
    r[3] = mju_dot(d->qfrc_damper, d->qvel, m->nv) + P_push; r[4] = mju_dot(d->qfrc_applied, d->qvel, m->nv) - P_push; r[5] = f->lift[0] + f->lift[1];
    const double *Ra = d->xmat + 9 * f->af, *Rw = d->xmat + 9 * f->lwing, wz[3] = {Rw[2], Rw[5], Rw[8]};
    mju_mulMatVec3(r + 6, Ra, d->qvel + f->vadr + 3);
    mju_mulMatTVec3(span, Ra, wz);
    r[9] = atan2(span[0], span[1]); r[10] = d->qpos[f->pq[0]]; r[11] = d->qpos[f->pq[1]];
    for (int t = 0; t < m->ntendon; t++) {
      const double e = d->ten_length[t] - m->tendon_lengthspring[2 * t + 1];
      if (e > 0) r[20] = fmax(r[20], m->tendon_stiffness[t] * e + m->tendon_damping[t] * d->ten_velocity[t]);
    }
    r[21] = f->clear[0]; r[22] = f->clear[1];
    if (f->on && i >= f->acc_from)
      for (int k = 0; k < 3; k++) { f->wrench[k] += F[k]; f->wrench[3 + k] += T[k]; }
    double chk = 0;
    for (int k = 0; k < m->nq; k++) chk += d->qpos[k];
    if (!isfinite(chk)) { f->bad = 1; break; }
  }
  mj_freeStack(d);
  return i;
}
