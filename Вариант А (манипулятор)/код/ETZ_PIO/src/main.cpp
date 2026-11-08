#include <Arduino.h>
#include <AS5600.h>
#include <Wire.h>

AS5600 as5600(&Wire1);
AS5600 as5601(&Wire);

// ---------------------------------------------------------------------------
// Angle tracker: накапливает угол с учётом перехода через 0/4096
// ---------------------------------------------------------------------------
struct AngleTracker
{
    double ratio;
    double last_raw = NAN;
    double accum_raw = 0;

    explicit AngleTracker(double r) : ratio(r) {}

    double update(double raw)
    {
        if (isnan(last_raw))
        {
            last_raw = raw;
            accum_raw = raw;
        }
        double d = raw - last_raw;
        if (d > 2048.0)      d -= 4096.0;
        else if (d < -2048.0) d += 4096.0;
        accum_raw += d;
        last_raw = raw;
        return accum_raw * (360.0 / 4096.0) / ratio;
    }
};

AngleTracker trk0(2.4);
AngleTracker trk1(1.0);

// ---------------------------------------------------------------------------
// PID (с простым anti-windup по насыщению)
// ---------------------------------------------------------------------------
struct PID
{
    double kp = 0, ki = 0, kd = 0;
    double i_limit = 20.0;
    double I = 0;
    double last_err = 0;
    double u = 0;
    bool have_last = false;

    void reset() { I = 0; last_err = 0; have_last = false; }

    double calc(double target, double actual, double dt, double sat_limit = 1e18)
    {
        double err = target - actual;
        while (err >  180.0) err -= 360.0;
        while (err < -180.0) err += 360.0;

        if (dt > 0.0 && ki != 0.0 && fabs(u) < sat_limit)
        {
            I += err * ki * dt;
            I = constrain(I, -i_limit, i_limit);
        }

        double D = 0.0;
        if (have_last && dt > 0.0) D = (err - last_err) / dt * kd;
        last_err  = err;
        have_last = true;
        u = err * kp + I + D;
        return u;
    }
};

// ---------------------------------------------------------------------------
// Stepper
// ---------------------------------------------------------------------------
struct Stepper
{
    int8_t   motor_sign   = 1;
    double   speed_micro  = 0;
    uint32_t next_step_us = 0;
    bool     level        = false;
    int8_t   latched_dir  = 0;

    int32_t  total_steps  = 0;   // кумулятивный счётчик всех выданных импульсов STEP

    int PIN_DIR  = 22;
    int PIN_STEP = 26;

    bool    step_mode   = false;
    int32_t steps_to_go = 0;

    void set_speed(double s)
    {
        step_mode   = false;
        steps_to_go = 0;
        speed_micro = s;
        if (fabs(s) < 1.0 && level)
        {
            digitalWrite(PIN_STEP, LOW);
            level = false;
        }
    }

    void stop()
    {
        step_mode   = false;
        steps_to_go = 0;
        speed_micro = 0.0;
        if (level) { digitalWrite(PIN_STEP, LOW); level = false; }
    }

    void move_steps(int32_t n, double speed)
    {
        if (n == 0) { stop(); return; }
        step_mode    = true;
        steps_to_go  = n;
        speed_micro  = (n > 0 ? 1.0 : -1.0) * fabs(speed);
        next_step_us = micros();
    }

    bool    is_moving()  const { return step_mode; }
    int32_t steps_left() const { return steps_to_go; }

    bool move_steps_blocking(int32_t n, double speed, uint32_t timeout_ms = 60000)
    {
        move_steps(n, speed);
        uint32_t t0 = millis();
        while (step_mode)
        {
            poll();
            if ((uint32_t)(millis() - t0) > timeout_ms) { stop(); return false; }
        }
        return true;
    }

    void poll()
    {
        if (step_mode && steps_to_go == 0)
        {
            if (level) { digitalWrite(PIN_STEP, LOW); level = false; }
            speed_micro = 0;
            step_mode   = false;
            return;
        }

        if (fabs(speed_micro) < 1.0) return;

        uint32_t now = micros();
        uint32_t period_us = (uint32_t)(1e6 / fabs(speed_micro));
        if (period_us < 6) period_us = 6;

        if ((int32_t)(now - next_step_us) > (int32_t)(period_us * 16))
        {
            next_step_us = now;
            if (level) { digitalWrite(PIN_STEP, LOW); level = false; }
        }

        for (int i = 0; i < 16; i++)
        {
            now = micros();
            if ((int32_t)(now - next_step_us) < 0) break;

            if (!level)
            {
                int8_t dir = (speed_micro > 0 ? 1 : -1) * motor_sign;
                if (dir != latched_dir)
                {
                    digitalWrite(PIN_DIR, dir > 0 ? HIGH : LOW);
                    latched_dir = dir;
                }
                digitalWrite(PIN_STEP, HIGH);
                level = true;

                total_steps += (speed_micro > 0 ? 1 : -1);

                next_step_us += 3;

                if (step_mode)
                {
                    steps_to_go += (speed_micro > 0 ? -1 : 1);
                    if (steps_to_go == 0)
                        break;
                }
            }
            else
            {
                digitalWrite(PIN_STEP, LOW);
                level = false;
                next_step_us += period_us - 3;
            }
        }
    }
};

Stepper step1;
Stepper step2;
Stepper step3;

// ---------------------------------------------------------------------------
// Утилиты
// ---------------------------------------------------------------------------
static double wrap180(double e)
{
    while (e >  180.0) e -= 360.0;
    while (e < -180.0) e += 360.0;
    return e;
}

// ---------------------------------------------------------------------------
// Обратная кинематика плоского 2-звенника
// ---------------------------------------------------------------------------
struct IKResult
{
    double theta0;
    double theta1;
    bool   ok;
};

IKResult solveIK(double x, double y,
                 double L1 = 150.0, double L2 = 150.0,
                 bool elbow_up = false)
{
    IKResult r{0.0, 0.0, false};

    double r2 = x * x + y * y;
    double rr = sqrt(r2);

    if (rr > L1 + L2 - 0.1)       return r;
    if (rr < fabs(L1 - L2) + 0.1) return r;

    double c1 = (r2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2);
    c1 = constrain(c1, -1.0, 1.0);

    double t1 = acos(c1);
    if (!elbow_up) t1 = -t1;

    double t0 = atan2(y, x)
              - atan2(L2 * sin(t1), L1 + L2 * cos(t1));

    r.theta0 = t0 * 180.0 / M_PI;
    r.theta1 = t1 * 180.0 / M_PI;
    r.ok     = true;
    return r;
}

// ---------------------------------------------------------------------------
// set_link: синхронное движение двух звеньев
// ---------------------------------------------------------------------------
bool set_link(double target0, double target1,
              double speed_dps = 400.0,
              uint32_t timeout_ms = 60000)
{
    const double STEPS_FULL = 200.0;
    const double MICROSTEPS = 2.0;

    const double k0 = trk0.ratio;
    const double k1 = trk1.ratio;

    const double SPD0 = STEPS_FULL * MICROSTEPS * k0 / 360.0;
    const double SPD1 = STEPS_FULL * MICROSTEPS * k1 / 360.0;

    const double TOL0 = 0.6 * 360.0 / (STEPS_FULL * MICROSTEPS * k0);
    const double TOL1 = 0.6 * 360.0 / (STEPS_FULL * MICROSTEPS * k1);

    const double KP_REF       = 300.0;
    const double FF_TAPER     = 15.0;
    const double FF_FOLL_GAIN = 1.08;
    const double CAP_LEAD     = 1.30;
    const double CAP_FOLL     = 2.20;
    const double RAMP_MS      = 250.0;
    const double VEL_WIN_US   = 10000;

    double a0_start = trk0.update(as5600.readAngle());
    double a1_start = trk1.update(as5601.readAngle());
    double d0 = wrap180(target0 - a0_start);
    double d1 = wrap180(target1 - a1_start);
    if (fabs(d0) < 0.01 && fabs(d1) < 0.01)
        return true;

    bool lead0 = (fabs(d0) * k0) >= (fabs(d1) * k1);

    double d_lead = lead0 ? d0 : d1;
    double d_foll = lead0 ? d1 : d0;
    double t_lead = lead0 ? target0 : target1;
    double t_foll = lead0 ? target1 : target0;
    double aL_st  = lead0 ? a0_start : a1_start;
    double aF_st  = lead0 ? a1_start : a0_start;

    const double SPD_L  = lead0 ? SPD0 : SPD1;
    const double SPD_F  = lead0 ? SPD1 : SPD0;
    const double k_lead = lead0 ? k0 : k1;
    const double k_foll = lead0 ? k1 : k0;
    const double TOL_L  = lead0 ? TOL0 : TOL1;
    const double TOL_F  = lead0 ? TOL1 : TOL0;

    const double V_L = speed_dps * SPD_L;
    const double V_F = speed_dps * SPD_F;

    const double KP_L = KP_REF * k_lead;
    const double KP_F = KP_REF * k_foll;

    bool lead_moving = fabs(d_lead) >= 0.01;

    double ff_ratio = (fabs(d_lead) > 1e-9) ? (d_foll / d_lead) : 0.0;

    const double V_LEAD_CAP = V_L * CAP_LEAD;
    const double V_FOLL_CAP = V_F * fmax(1.0, fabs(ff_ratio)) * CAP_FOLL;

    PID pid_lead, pid_foll;
    pid_lead.kp = KP_L;
    pid_foll.kp = KP_F;
    pid_foll.ki = 20.0;
    pid_foll.i_limit = 0.12 * V_F * fmax(1.0, fabs(ff_ratio));

    uint32_t t_start = millis();
    uint32_t last_us = micros();

    uint32_t last_vs_us = micros();
    double   a_lead_vs  = NAN;
    double   v_lead     = 0.0;

    uint32_t dbg_it = 0, dbg_ms = millis(), dbg_last = 0;
    double   sum0 = 0, sum1 = 0, max_ef = 0;

    while (true)
    {
        uint32_t now_us = micros();
        double   dt     = (now_us - last_us) * 1e-6;
        last_us = now_us;
        if (dt <= 0.0) continue;

        double a0 = trk0.update(as5600.readAngle());
        double a1 = trk1.update(as5601.readAngle());
        double a_lead = lead0 ? a0 : a1;
        double a_foll = lead0 ? a1 : a0;

        if ((uint32_t)(now_us - last_vs_us) >= (uint32_t)VEL_WIN_US)
        {
            double dtv = (now_us - last_vs_us) * 1e-6;
            if (!isnan(a_lead_vs))
                v_lead = (a_lead - a_lead_vs) / dtv;
            a_lead_vs  = a_lead;
            last_vs_us = now_us;
        }

        double progress = lead_moving ? (a_lead - aL_st) / d_lead : 1.0;
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;

        double ideal_foll = aF_st + d_foll * progress;
        double e_lead = wrap180(t_lead - a_lead);
        double e_foll = wrap180(ideal_foll - a_foll);

        if (progress >= 1.0 && fabs(e_lead) < TOL_L && fabs(e_foll) < TOL_F)
        {
            step1.stop();
            step2.stop();
            return true;
        }
        if ((uint32_t)(millis() - t_start) > timeout_ms)
        {
            step1.stop();
            step2.stop();
            return false;
        }

        double ramp = fmin(1.0, (double)(millis() - t_start) / RAMP_MS);

        double taper_lead = fmin(1.0, fabs(e_lead) / FF_TAPER);
        double v_ff_lead = lead_moving
                         ? ((e_lead >= 0.0 ? +1.0 : -1.0) * V_L * taper_lead)
                         : 0.0;

        double v_ff_foll = (v_lead * ff_ratio * SPD_F) * FF_FOLL_GAIN;

        double u_lead = lead_moving ? pid_lead.calc(t_lead,     a_lead, dt, V_LEAD_CAP) : 0.0;
        double u_foll =               pid_foll.calc(ideal_foll, a_foll, dt, V_FOLL_CAP);

        double s_lead = v_ff_lead + u_lead * 2.0;
        double s_foll = v_ff_foll + u_foll * 2.0;

        double cap_lead_now = V_LEAD_CAP * ramp;
        double cap_foll_now = V_FOLL_CAP * ramp;
        s_lead = constrain(s_lead, -cap_lead_now, cap_lead_now);
        s_foll = constrain(s_foll, -cap_foll_now, cap_foll_now);

        if (fabs(s_lead) < 3.0) s_lead = 0.0;
        if (fabs(s_foll) < 3.0) s_foll = 0.0;

        double s0 = lead0 ? s_lead : s_foll;
        double s1 = lead0 ? s_foll : s_lead;

        step1.set_speed(s0);
        step2.set_speed(s1);
        step1.poll();
        step2.poll();
        step3.poll();

        dbg_it++;
        sum0 += fabs(s0);
        sum1 += fabs(s1);
        if (fabs(e_foll) > max_ef) max_ef = fabs(e_foll);
        uint32_t m = millis();
        if (m - dbg_ms >= 1000)
        {
            if (Serial.availableForWrite() >= 100)
            {
                uint32_t n = dbg_it - dbg_last;
                Serial.print("Hz=");    Serial.print(n * 1000.0 / (m - dbg_ms), 0);
                Serial.print(" |s0|="); Serial.print(sum0 / n, 0);
                Serial.print(" |s1|="); Serial.print(sum1 / n, 0);
                Serial.print(" capF="); Serial.print(V_FOLL_CAP, 0);
                Serial.print(" vL=");   Serial.print(v_lead, 1);
                Serial.print(" ffF=");  Serial.print(v_ff_foll, 0);
                Serial.print(" maxEf=");Serial.println(max_ef, 2);
            }
            dbg_ms   = m;
            dbg_last = dbg_it;
            sum0 = sum1 = 0;
            max_ef = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// mm → шаги для X
// ---------------------------------------------------------------------------
int mmtostepx(double mm){
    return -(200 * 32 / 2 / 20) * mm;
}

void movex(double mm){
    step3.move_steps(mmtostepx(mm), 20000);
}

// ---------------------------------------------------------------------------
// Глобальная (абсолютная) позиция X
// ---------------------------------------------------------------------------
int32_t x_home_steps = 0;   // step3.total_steps в момент calib0
bool    x_homed      = false;

// Текущая абсолютная позиция X в мм. 0 = точка, где сработал концевик.
double current_x_mm()
{
    if (!x_homed) return 0.0;
    return (double)(step3.total_steps - x_home_steps) / mmtostepx(1.0);
}

// ---------------------------------------------------------------------------
// move_xyz: синхронное движение по X (относительно) + двум звеньям
// ---------------------------------------------------------------------------
bool move_xyz(double x_mm, double target0, double target1,
              double speed_dps   = 400.0,
              double X_VMAX      = 20000.0,
              uint32_t timeout_ms = 60000)
{
    const double STEPS_FULL = 200.0;
    const double MICROSTEPS = 2.0;

    const double SPD0 = STEPS_FULL * MICROSTEPS * trk0.ratio / 360.0;
    const double SPD1 = STEPS_FULL * MICROSTEPS * trk1.ratio / 360.0;

    double a0_st = trk0.update(as5600.readAngle());
    double a1_st = trk1.update(as5601.readAngle());

    double d0  = wrap180(target0 - a0_st);
    double d1  = wrap180(target1 - a1_st);
    int32_t dx = mmtostepx(x_mm);

    double d0_ms = d0 * SPD0;
    double d1_ms = d1 * SPD1;
    double dx_ms = (double)dx;

    double dist[3] = { fabs(d0_ms), fabs(d1_ms), fabs(dx_ms) };
    if (dist[0] < 0.5 && dist[1] < 0.5 && dist[2] < 0.5) return true;

    double vmax[3] = { speed_dps * SPD0, speed_dps * SPD1, X_VMAX };
    double t[3]    = { dist[0] / vmax[0], dist[1] / vmax[1], dist[2] / vmax[2] };

    int lead = 0;
    if (t[1] > t[lead]) lead = 1;
    if (t[2] > t[lead]) lead = 2;

    double d_ms[3] = { d0_ms, d1_ms, dx_ms };
    if (fabs(d_ms[lead]) < 1e-6) return true;

    Serial.print("start: t0="); Serial.print(t[0], 2);
    Serial.print(" t1=");       Serial.print(t[1], 2);
    Serial.print(" tX=");       Serial.print(t[2], 2);
    Serial.print(" lead=");     Serial.println(lead);

    if (dx != 0) {
        step3.step_mode   = true;
        step3.steps_to_go = dx;
        step3.speed_micro = 0;
        step3.next_step_us = micros();
    } else {
        step3.stop();
    }

    const double TOL0 = 0.6 * 360.0 / (STEPS_FULL * MICROSTEPS * trk0.ratio);
    const double TOL1 = 0.6 * 360.0 / (STEPS_FULL * MICROSTEPS * trk1.ratio);

    const double KP             = 50.0;
    const double FF_TAPER_STEPS = 40.0;
    const double RAMP_MS        = 250.0;
    const double CAP_LEAD_MULT  = 1.30;
    const double CAP_FOLL_MULT  = 3.00;
    const uint32_t VEL_WIN_US   = 10000;

    uint32_t t_start    = millis();
    uint32_t last_us    = micros();
    uint32_t last_vs_us = micros();
    double   lead_pos_vs = NAN;
    double   v_lead_meas = 0.0;

    uint32_t dbg_it = 0, dbg_ms = millis(), dbg_last = 0;

    while (true)
    {
        uint32_t now_us = micros();
        double dt = (now_us - last_us) * 1e-6;
        last_us = now_us;
        if (dt <= 0.0) continue;

        double a0 = trk0.update(as5600.readAngle());
        double a1 = trk1.update(as5601.readAngle());
        double x_moved = (double)(dx - step3.steps_to_go);

        double now_ms[3] = { (a0 - a0_st) * SPD0,
                             (a1 - a1_st) * SPD1,
                             x_moved };

        double progress = now_ms[lead] / d_ms[lead];
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;

        double err[3];
        for (int i = 0; i < 3; i++)
            err[i] = d_ms[i] * progress - now_ms[i];

        if (progress >= 1.0 - 1e-6 &&
            fabs(err[0] / SPD0) < TOL0 &&
            fabs(err[1] / SPD1) < TOL1 &&
            labs(step3.steps_to_go) < 2)
        {
            step1.stop(); step2.stop(); step3.stop();
            Serial.print("move OK in "); Serial.print(millis() - t_start);
            Serial.print(" ms, lead="); Serial.println(lead);
            return true;
        }
        if ((uint32_t)(millis() - t_start) > timeout_ms) {
            step1.stop(); step2.stop(); step3.stop();
            Serial.print("move TIMEOUT  err0="); Serial.print(err[0], 1);
            Serial.print(" err1="); Serial.print(err[1], 1);
            Serial.print(" stg="); Serial.println(step3.steps_to_go);
            return false;
        }

        if ((uint32_t)(now_us - last_vs_us) >= VEL_WIN_US) {
            double dtv = (now_us - last_vs_us) * 1e-6;
            if (!isnan(lead_pos_vs))
                v_lead_meas = (now_ms[lead] - lead_pos_vs) / dtv;
            lead_pos_vs = now_ms[lead];
            last_vs_us  = now_us;
        }

        double ramp = fmin(1.0, (double)(millis() - t_start) / RAMP_MS);

        // === 1) Команда ведущей оси ===
        double err_lead_abs = d_ms[lead] - now_ms[lead];
        double taper_lead   = fmin(1.0, fabs(err_lead_abs) / FF_TAPER_STEPS);
        double v_ff_lead    = (err_lead_abs >= 0.0 ? +1.0 : -1.0)
                            * vmax[lead] * taper_lead;
        double u_lead       = err_lead_abs * KP;
        double cap_lead     = vmax[lead] * ramp * CAP_LEAD_MULT;
        double cmd_lead     = constrain(v_ff_lead + u_lead, -cap_lead, cap_lead);

        // === 2) Команды остальных осей ===
        double cmd[3];
        for (int i = 0; i < 3; i++) {
            if (i == lead) {
                cmd[i] = cmd_lead;
            } else {
                double ratio = d_ms[i] / d_ms[lead];
                double ff    = cmd_lead * ratio;
                double cap_f = vmax[i] * ramp
                             * fmax(1.0, fabs(ratio))
                             * CAP_FOLL_MULT;
                cmd[i] = constrain(ff + err[i] * KP, -cap_f, cap_f);
            }
            if (fabs(cmd[i]) < 3.0) cmd[i] = 0.0;
        }

        step1.set_speed(cmd[0]);
        step2.set_speed(cmd[1]);
        if (step3.step_mode) step3.speed_micro = cmd[2];

        step1.poll();
        step2.poll();
        step3.poll();

        // --------------------------------------------------------------
        // Диагностика раз в секунду
        // --------------------------------------------------------------
        dbg_it++;
        uint32_t m = millis();
        if (m - dbg_ms >= 1000 && Serial.availableForWrite() >= 160) {
            uint32_t n = dbg_it - dbg_last;
            Serial.print("prog="); Serial.print(progress, 3);
            Serial.print(" Hz=");   Serial.print(n * 1000.0 / (m - dbg_ms), 0);
            Serial.print(" cmdL="); Serial.print(cmd_lead, 0);
            Serial.print(" vL=");   Serial.print(v_lead_meas, 0);
            Serial.print(" e0=");   Serial.print(err[0], 1);
            Serial.print(" e1=");   Serial.print(err[1], 1);
            Serial.print(" eX=");   Serial.print(err[2], 1);
            Serial.print(" stg=");  Serial.println(step3.steps_to_go);
            dbg_ms = m; dbg_last = dbg_it;
        }
    }
}

// ---------------------------------------------------------------------------
// АБСОЛЮТНОЕ движение: x_abs — целевая координата X в мм, 0 = home.
// ---------------------------------------------------------------------------
void move(double x_abs, double y, double z)
{
    if (!x_homed) {
        Serial.println("move: X not homed, call calib0() first");
        return;
    }
    IKResult i = solveIK(y, z);
    if (!i.ok) {
        Serial.print("IK fail: r=");
        Serial.print(sqrt(y * y + z * z), 1);
        Serial.println(" mm");
        return;
    }
    double dx = x_abs - current_x_mm();
    move_xyz(dx, i.theta0, i.theta1);
}

// ---------------------------------------------------------------------------
// ОТНОСИТЕЛЬНОЕ движение: dx — смещение X в мм (старое поведение).
// ---------------------------------------------------------------------------
void move_rel(double dx, double y, double z)
{
    IKResult i = solveIK(y, z);
    if (!i.ok) {
        Serial.print("IK fail: r=");
        Serial.print(sqrt(y * y + z * z), 1);
        Serial.println(" mm");
        return;
    }
    move_xyz(dx, i.theta0, i.theta1);
}

// ---------------------------------------------------------------------------
// Захват
// ---------------------------------------------------------------------------
void grab()    { digitalWrite(14, 1); }
void release() { digitalWrite(14, 0); }
void togleMag(){ digitalWrite(14, !digitalRead(14)); }

// ---------------------------------------------------------------------------
// Хоминг X: едем до концевика, запоминаем home
// ---------------------------------------------------------------------------
void calib0()
{
    step3.set_speed(10000);
    while (digitalRead(0)) {
        step3.poll();
    }
    step3.stop();
    x_home_steps = step3.total_steps;
    x_homed      = true;
    set_link(125, -160);
}

// ---------------------------------------------------------------------------
// setup / loop
// ---------------------------------------------------------------------------
void setup()
{
    Serial.begin(115200);

    Wire1.setSDA(10);
    Wire1.setSCL(11);
    Wire.setSDA(12);
    Wire.setSCL(13);
    Wire1.begin();
    Wire.begin();
    Wire1.setClock(400000);
    Wire.setClock(400000);

    as5600.begin();
    as5601.begin();

    pinMode(step1.PIN_DIR, OUTPUT);
    pinMode(step1.PIN_STEP, OUTPUT);
    digitalWrite(step1.PIN_DIR, LOW);
    digitalWrite(step1.PIN_STEP, LOW);
    step1.motor_sign = -1;

    step2.PIN_DIR  = 19;
    step2.PIN_STEP = 20;
    pinMode(step2.PIN_DIR, OUTPUT);
    pinMode(step2.PIN_STEP, OUTPUT);
    digitalWrite(step2.PIN_DIR, LOW);
    digitalWrite(step2.PIN_STEP, LOW);

    step3.PIN_DIR  = 16;
    step3.PIN_STEP = 17;
    pinMode(step3.PIN_DIR, OUTPUT);
    pinMode(step3.PIN_STEP, OUTPUT);
    digitalWrite(step3.PIN_DIR, LOW);
    digitalWrite(step3.PIN_STEP, LOW);

    pinMode(14, OUTPUT);
    pinMode(15, OUTPUT);
    pinMode(0, INPUT_PULLUP);
    digitalWrite(15, HIGH);

    calib0();

    move( 35, 275,  20);
    move( 35, 275,  10);
    grab();
    move( 35, 275, 100);
    move(225, 130, 100);
    move(225, 140,   10);
    release();
    move(225, 140,  50);
    calib0();

    Serial.print("final X = ");
    Serial.print(current_x_mm(), 2);
    Serial.println(" mm");
}

void loop(){

}