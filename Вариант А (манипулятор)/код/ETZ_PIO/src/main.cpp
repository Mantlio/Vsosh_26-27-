#include <Arduino.h>
#include <AS5600.h>
#include <Wire.h>

AS5600 as5600(&Wire1);
AS5600 as5601(&Wire);

#define LED_PIN 15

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
        if (d > 2048.0)
            d -= 4096.0;
        else if (d < -2048.0)
            d += 4096.0;
        accum_raw += d;
        last_raw = raw;
        return angle();
    }
    double angle() const { return accum_raw * (360.0 / 4096.0) / ratio; }
};

AngleTracker trk0(2.4); // энкодер на валу мотора 0 (редуктор 2.4)
AngleTracker trk1(1.0); // энкодер на валу сустава 1

bool magnet_streaming = false;
uint32_t magnet_stream_last_ms = 0;

// ============================================================
// PID
// ============================================================
struct PID
{
    double kp = 0, ki = 0, kd = 0;
    double i_limit = 40.0;
    double I = 0;
    double last_err = 0;
    double u = 0;
    bool have_last = false;
    void reset()
    {
        I = 0;
        last_err = 0;
        have_last = false;
    }
    double calc(double target, double actual, double dt, double sat_limit = 1e18)
    {
        double err = target - actual;
        while (err > 180.0)
            err -= 360.0;
        while (err < -180.0)
            err += 360.0;
        if (dt > 0.0 && ki != 0.0 && fabs(u) < sat_limit)
        {
            I += err * ki * dt;
            I = constrain(I, -i_limit, i_limit);
        }
        double D = 0.0;
        if (have_last && dt > 0.0)
            D = (err - last_err) / dt * kd;
        last_err = err;
        have_last = true;
        u = err * kp + I + D;
        return u;
    }
};

// Непрерывное удержание двух суставов, обслуживается из loop().
bool hold_active = false;
double hold_target0 = 0.0;
double hold_target1 = 0.0;
PID hold_pid0, hold_pid1;
uint32_t hold_prev_us = 0;
bool emergency_stop_latched = false;
bool command_aborted = false;

// ============================================================
// Stepper
// ============================================================
struct Stepper
{
    int8_t motor_sign = 1;
    double speed_micro = 0;
    uint32_t next_step_us = 0;
    bool level = false;
    int8_t latched_dir = 0;
    int32_t total_steps = 0;
    int PIN_DIR = 22;
    int PIN_STEP = 26;
    bool step_mode = false;
    int32_t steps_to_go = 0;

    void set_speed(double s)
    {
        step_mode = false;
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
        step_mode = false;
        steps_to_go = 0;
        speed_micro = 0.0;
        if (level)
        {
            digitalWrite(PIN_STEP, LOW);
            level = false;
        }
    }
    void move_steps(int32_t n, double speed)
    {
        if (n == 0)
        {
            stop();
            return;
        }
        step_mode = true;
        steps_to_go = n;
        speed_micro = (n > 0 ? 1.0 : -1.0) * fabs(speed);
        next_step_us = micros();
    }
    bool is_moving() const { return step_mode; }

    void poll()
    {
        if (step_mode && steps_to_go == 0)
        {
            if (level)
            {
                digitalWrite(PIN_STEP, LOW);
                level = false;
            }
            speed_micro = 0;
            step_mode = false;
            return;
        }
        if (fabs(speed_micro) < 1.0)
            return;
        uint32_t now = micros();
        uint32_t period_us = (uint32_t)(1e6 / fabs(speed_micro));
        if (period_us < 6)
            period_us = 6;
        if ((int32_t)(now - next_step_us) > (int32_t)(period_us * 16))
        {
            next_step_us = now;
            if (level)
            {
                digitalWrite(PIN_STEP, LOW);
                level = false;
            }
        }
        for (int i = 0; i < 16; i++)
        {
            now = micros();
            if ((int32_t)(now - next_step_us) < 0)
                break;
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

Stepper step1, step2, step3;

// ============================================================
// Kinematics
// ============================================================
static double wrap180(double e)
{
    while (e > 180.0)
        e -= 360.0;
    while (e < -180.0)
        e += 360.0;
    return e;
}

struct IKResult
{
    double theta0;
    double theta1;
    bool ok;
};

IKResult solveIK(double x, double y, double L1 = 150, double L2 = 150, bool elbow_up = false)
{
    IKResult r{0.0, 0.0, false};
    double r2 = x * x + y * y;
    double rr = sqrt(r2);
    if (rr > L1 + L2 - 0.1)
        return r;
    if (rr < fabs(L1 - L2) + 0.1)
        return r;
    double c1 = (r2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2);
    c1 = constrain(c1, -1.0, 1.0);
    double t1 = acos(c1);
    if (!elbow_up)
        t1 = -t1;
    double t0 = atan2(y, x) - atan2(L2 * sin(t1), L1 + L2 * cos(t1));
    r.theta0 = t0 * 180.0 / M_PI;
    r.theta1 = t1 * 180.0 / M_PI;
    r.ok = true;
    return r;
}

void forwardKinematics(double a0_deg, double a1_deg, double &y, double &z,
                       double L1 = 150, double L2 = 150)
{
    double t0 = a0_deg * M_PI / 180.0;
    double t1 = a1_deg * M_PI / 180.0;
    y = L1 * cos(t0) + L2 * cos(t0 + t1);
    z = L1 * sin(t0) + L2 * sin(t0 + t1);
}

// ============================================================
// Belt coupling: k зависит от a0 (эмпирически из калибровки)
// Значения из твоей v2-калибровки по forward-замерам:
//   a0 ≈ 20° → k ≈ -0.26
//   a0 ≈ 45° → k ≈ -0.55
//   a0 ≈ 70° → k ≈ -0.52
// Экстраполируем на границы 0 и 90.
// ============================================================
double belt_k_at(double a0_deg)
{
    static const double A[] = {0.0, 20.0, 45.0, 70.0, 90.0};
    static const double K[] = {-0.20, -0.26, -0.55, -0.52, -0.45};
    double a = fabs(a0_deg);
    if (a <= A[0])
        return K[0];
    if (a >= A[4])
        return K[4];
    for (int i = 0; i < 4; i++)
    {
        if (a <= A[i + 1])
        {
            double t = (a - A[i]) / (A[i + 1] - A[i]);
            return K[i] + (K[i + 1] - K[i]) * t;
        }
    }
    return K[4];
}

inline double joint1_eff(double /*a0*/, double a1) { return a1; }

static const double STEPS_PER_DEG_M0 = 6400.0 * 2.4 / 360.0;
static const double STEPS_PER_DEG_M1 = 6400.0 * 80.0 / 36.0 / 360.0;
static const double VMAX_M0 = 3000.0;
static const double VMAX_M1 = 3000.0;

double gx = 0, gy = 0, gz = 0;
double x_position = 0;
bool x_homed = false;
int mmtostepx(double mm) { return -(int)(160.0 * mm); }
void grab() { digitalWrite(14, 1); }
void release() { digitalWrite(14, 0); }
void togleMag() { digitalWrite(14, !digitalRead(14)); }

void triggerEmergencyStop()
{
    if (fabs(step3.speed_micro) >= 1.0)
        x_homed = false;

    step1.stop();
    step2.stop();
    step3.stop();
    hold_active = false;
    hold_pid0.reset();
    hold_pid1.reset();
    magnet_streaming = false;
    emergency_stop_latched = true;
    command_aborted = true;
    Serial.println(F("ERROR: EMERGENCY STOP"));
}

bool pollEmergencyStop()
{
    bool requested = false;
    // Discard queued input while moving so the emergency byte cannot sit behind another command.
    while (Serial.available())
    {
        if ((uint8_t)Serial.read() == 0x03)
            requested = true;
    }

    if (!requested)
        return false;

    if (!emergency_stop_latched)
        triggerEmergencyStop();
    else
        command_aborted = true;

    return true;
}

void set_link(double target_ang0, double target_ang1, uint32_t timeout_ms = 10000)
{
    PID p0, p1;
    p0.kp = 80;
    p1.kp = 80;
    uint32_t t_prev_us = micros();
    uint32_t t0 = millis();
    while (true)
    {
        if (pollEmergencyStop())
            return;

        step1.poll();
        step2.poll();
        step3.poll();
        trk0.update(as5600.readAngle());
        trk1.update(as5601.readAngle());
        uint32_t now_us = micros();
        double dt = (now_us - t_prev_us) * 1e-6;
        t_prev_us = now_us;
        double a0w = wrap180(trk0.angle());
        double a1w = wrap180(trk1.angle());
        p0.calc(target_ang0, a0w, dt);
        p1.calc(target_ang1, a1w, dt);
        step1.set_speed(constrain(p0.u, -VMAX_M0, VMAX_M0));
        step2.set_speed(constrain(p1.u, -VMAX_M1, VMAX_M1));
        double e0 = wrap180(target_ang0 - a0w);
        double e1 = wrap180(target_ang1 - a1w);
        if (fabs(e0) + fabs(e1) <= 0.5)
            break;
        if (millis() - t0 > timeout_ms)
            break;
    }
    step1.stop();
    step2.stop();
}

void moveAxis0Only(double a0_target, uint32_t timeout_ms = 4000)
{
    PID p0;
    p0.kp = 80;
    uint32_t t_prev_us = micros();
    uint32_t t0 = millis();
    while (true)
    {
        if (pollEmergencyStop())
            return;

        step1.poll();
        step3.poll();
        trk0.update(as5600.readAngle());
        uint32_t now_us = micros();
        double dt = (now_us - t_prev_us) * 1e-6;
        t_prev_us = now_us;
        double a0w = wrap180(trk0.angle());
        p0.calc(a0_target, a0w, dt);
        step1.set_speed(constrain(p0.u, -VMAX_M0, VMAX_M0));
        if (fabs(wrap180(a0_target - a0w)) < 0.5)
            break;
        if (millis() - t0 > timeout_ms)
            break;
    }
    step1.stop();
}

void moveAxis1Only(double a1_target, uint32_t timeout_ms = 4000)
{
    PID p1;
    p1.kp = 80;
    uint32_t t_prev_us = micros();
    uint32_t t0 = millis();
    while (true)
    {
        if (pollEmergencyStop())
            return;

        step2.poll();
        step3.poll();
        trk1.update(as5601.readAngle());
        uint32_t now_us = micros();
        double dt = (now_us - t_prev_us) * 1e-6;
        t_prev_us = now_us;
        double a1w = wrap180(trk1.angle());
        p1.calc(a1_target, a1w, dt);
        step2.set_speed(constrain(p1.u, -VMAX_M1, VMAX_M1));
        if (fabs(wrap180(a1_target - a1w)) < 0.5)
            break;
        if (millis() - t0 > timeout_ms)
            break;
    }
    step2.stop();
}

bool calib0(uint32_t timeout_ms = 20000)
{
    // Концевик подключён к GND: INPUT_PULLUP, активный уровень LOW.
    // До подтверждённого HOME координату X считать неизвестной.
    x_homed = false;
    step3.stop();

    const uint32_t started = millis();
    step3.set_speed(10000); // Направление поиска оставлено как в исходной прошивке.
    while (digitalRead(0) == HIGH)
    {
        if (pollEmergencyStop())
            return false;

        step3.poll();
        if (millis() - started >= timeout_ms)
        {
            step3.stop();
            Serial.println(F("ERROR: HOME timeout; check switch and X direction"));
            return false;
        }
    }
    step3.stop();

    // Проверка стабильного срабатывания, чтобы не принять помеху за HOME.
    delay(30);
    if (digitalRead(0) != LOW)
    {
        Serial.println(F("ERROR: HOME switch unstable"));
        return false;
    }

    trk0.update(as5600.readAngle());
    trk1.update(as5601.readAngle());
    forwardKinematics(trk0.angle(), trk1.angle(), gy, gz);
    gx = 0.0;
    x_position = 0.0;
    x_homed = true;
    Serial.println(F("XHOME:0"));
    return true;
}

void calibrateBeltK()
{

    const double A0_TESTS[] = {20, 45, 70};
    const double A1_TESTS[] = {-120, -80, -40, 0};

    set_link(45, -60, 8000);
    delay(600);

    // bucket[0] ≈ 20°, bucket[1] ≈ 45°, bucket[2] ≈ 70°
    double k_bucket[3] = {0, 0, 0};
    int n_bucket[3] = {0, 0, 0};

    for (double a1_test : A1_TESTS)
    {
        for (int bi = 0; bi < 3; bi++)
        {
            double a0_test = A0_TESTS[bi];

            // ---- forward +10° ----
            set_link(a0_test, a1_test, 8000);
            delay(500);
            trk0.update(as5600.readAngle());
            trk1.update(as5601.readAngle());
            double a0_s = trk0.angle(), a1_s = trk1.angle();
            step2.stop();
            delay(60);
            moveAxis0Only(a0_test + 10.0, 4000);
            delay(200);
            trk0.update(as5600.readAngle());
            trk1.update(as5601.readAngle());
            double d0_f = trk0.angle() - a0_s;
            double d1_f = trk1.angle() - a1_s;

            // ---- reverse −10° (sanity check) ----
            set_link(a0_test, a1_test, 8000);
            delay(500);
            trk0.update(as5600.readAngle());
            trk1.update(as5601.readAngle());
            a0_s = trk0.angle();
            a1_s = trk1.angle();
            step2.stop();
            delay(60);
            moveAxis0Only(a0_test - 10.0, 4000);
            delay(200);
            trk0.update(as5600.readAngle());
            trk1.update(as5601.readAngle());
            double d0_r = trk0.angle() - a0_s;
            double d1_r = trk1.angle() - a1_s;

            const char *reason = nullptr;
            if (d0_f * d0_r > 0)
                reason = "same dir";
            else if (fabs(fabs(d0_f) - fabs(d0_r)) > 2.0)
                reason = "|d0| mismatch";
            else if (fabs(d0_f) < 5)
                reason = "small d0";
            else if (fabs(d1_f) > 12)
                reason = "fwd d1 too big";

            if (!reason)
            {
                // reverse только для проверки знака (связь есть)
                if (d1_f * d1_r > 0)
                {
                    reason = "no belt signature";
                }
            }

            if (!reason)
            {
                double k_f = d1_f / d0_f;
                if (fabs(k_f) > 1.2)
                {
                    reason = "|k|>1.2";
                }
                else
                {
                    k_bucket[bi] += k_f;
                    n_bucket[bi]++;
                }
            }
        }
    }

    set_link(45, -60, 8000);
}

// Перемещение только линейной оси X. Не вызывает IK и не трогает суставные оси.
void moveXOnly(double x_target, double feed_mm_s = 60.0,
               uint32_t timeout_ms = 15000)
{
    if (!x_homed)
    {
        Serial.println(F("ERROR: X not homed; send HOME first"));
        return;
    }
    const double dx = x_target - gx;
    const int32_t steps_x = mmtostepx(dx);

    if (steps_x == 0)
    {
        gx = x_target;
        x_position = gx;
        return;
    }

    double speed = fabs((double)steps_x) * feed_mm_s / fabs(dx);
    if (speed > 40000.0)
        speed = 40000.0;

    step3.move_steps(steps_x, speed);

    const uint32_t started = millis();
    while (step3.is_moving())
    {
        if (pollEmergencyStop())
            return;

        step3.poll();
        if (millis() - started >= timeout_ms)
        {
            step3.stop();
            x_homed = false; // После тайм-аута фактическое положение неизвестно.
            Serial.println(F("ERROR: MOVEX timeout; X position invalid, HOME required"));
            return;
        }
    }

    step3.stop();
    gx = x_target;
    x_position = gx;
}

void move(double x1, double y1, double z1,
          double feed_mm_s = 60.0,
          uint32_t timeout_ms = 15000)
{
    if (!x_homed)
    {
        Serial.println(F("ERROR: X not homed; send HOME first"));
        return;
    }
    IKResult ik_end = solveIK(y1, z1);
    if (!ik_end.ok)
    {
        Serial.println(F("IK fail"));
        return;
    }

    trk0.update(as5600.readAngle());
    trk1.update(as5601.readAngle());
    double start_a0 = trk0.angle();
    double start_a1 = trk1.angle();
    double y0, z0;
    forwardKinematics(start_a0, start_a1, y0, z0);
    gy = y0;
    gz = z0;

    double x0 = gx;
    double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    double dist = sqrt(dx * dx + dy * dy + dz * dz);
    if (dist < 1e-3)
        return;
    double T = dist / feed_mm_s;
    if (T < 0.05)
        T = 0.05;

    bool use_cartesian = solveIK(y0, z0).ok;
    if (!use_cartesian)
        Serial.println(F("IK fail"));

    int32_t steps_x = mmtostepx(dx);
    if (steps_x != 0)
    {
        double vx = fabs((double)steps_x) / T;
        if (vx > 40000.0)
            vx = 40000.0;
        step3.move_steps(steps_x, vx);
    }
    else
    {
        step3.stop();
    }

    PID p0, p1;
    p0.kp = 80;
    p1.kp = 80;
    p0.ki = 5;
    p1.ki = 5;
    p0.kd = 20;
    p1.kd = 20;

    uint32_t t_start_ms = millis();
    uint32_t t_prev_us = micros();

    while (true)
    {
        if (pollEmergencyStop())
            return;

        step1.poll();
        step2.poll();
        step3.poll();
        uint32_t now_us = micros();
        double dt = (now_us - t_prev_us) * 1e-6;
        t_prev_us = now_us;

        double tel = (millis() - t_start_ms) * 1e-3;
        double s_raw = tel / T;
        double s = s_raw > 1.0 ? 1.0 : s_raw;

        double tgt0, tgt1;
        if (use_cartesian)
        {
            IKResult ik = solveIK(y0 + dy * s, z0 + dz * s);
            if (ik.ok)
            {
                tgt0 = ik.theta0;
                tgt1 = ik.theta1;
            }
            else
            {
                tgt0 = start_a0 + (ik_end.theta0 - start_a0) * s;
                tgt1 = start_a1 + (ik_end.theta1 - start_a1) * s;
            }
        }
        else
        {
            tgt0 = start_a0 + (ik_end.theta0 - start_a0) * s;
            tgt1 = start_a1 + (ik_end.theta1 - start_a1) * s;
        }

        double ff0 = 0.0, ff1 = 0.0;
        if (use_cartesian && s_raw > 0.0 && s_raw < 1.0)
        {
            const double EPS = 0.002;
            double s_hi = s_raw + EPS;
            if (s_hi > 1.0)
                s_hi = 1.0;
            double s_lo = s_raw - EPS;
            if (s_lo < 0.0)
                s_lo = 0.0;
            double ds = s_hi - s_lo;
            if (ds > 1e-6)
            {
                IKResult ik_hi = solveIK(y0 + dy * s_hi, z0 + dz * s_hi);
                IKResult ik_lo = solveIK(y0 + dy * s_lo, z0 + dz * s_lo);
                if (ik_hi.ok && ik_lo.ok)
                {
                    double dth0_ds = wrap180(ik_hi.theta0 - ik_lo.theta0) / ds;
                    double dth1_ds = wrap180(ik_hi.theta1 - ik_lo.theta1) / ds;
                    double ds_dt = 1.0 / T;
                    ff0 = dth0_ds * ds_dt * STEPS_PER_DEG_M0;
                    ff1 = dth1_ds * ds_dt * STEPS_PER_DEG_M1;
                }
            }
        }

        trk0.update(as5600.readAngle());
        trk1.update(as5601.readAngle());
        double a0w_now = wrap180(trk0.angle());
        double k_now = belt_k_at(a0w_now);
        double v0_joint_dps = ff0 / STEPS_PER_DEG_M0;
        ff1 -= k_now * v0_joint_dps * STEPS_PER_DEG_M1;

        double a1 = trk1.angle();
        double a0w = wrap180(trk0.angle());
        double a1w = wrap180(a1);

        p0.calc(tgt0, a0w, dt);
        p1.calc(tgt1, a1w, dt);

        step1.set_speed(constrain(ff0 + p0.u, -VMAX_M0, VMAX_M0));
        step2.set_speed(constrain(ff1 + p1.u, -VMAX_M1, VMAX_M1));

        if (s >= 1.0 && !step3.is_moving())
        {
            double e0 = wrap180(ik_end.theta0 - a0w);
            double e1 = wrap180(ik_end.theta1 - a1w);
            if (fabs(e0) + fabs(e1) <= 1)
                break;
        }
    }

    step1.stop();
    step2.stop();
    step3.stop();
    trk0.update(as5600.readAngle());
    trk1.update(as5601.readAngle());
    gx = x1;
    forwardKinematics(trk0.angle(), trk1.angle(), gy, gz);
    x_position = gx;
}

bool parseNumber(const char *token, double &value)
{
    if (!token || !*token)
        return false;

    char *end;
    value = strtod(token, &end);

    return end != token && *end == '\0' && isfinite(value);
}

void processSerialCommand(char *line)
{
    char *args[5];
    int count = 0;

    char *token = strtok(line, " ,\t");

    while (token && count < 5)
    {
        args[count++] = token;
        token = strtok(nullptr, " ,\t");
    }

    if (token)
    {
        Serial.println("ERROR: too many arguments");
        return;
    }

    if (count == 0)
        return;

    command_aborted = false;
    if (strcmp(args[0], "RESETSTOP") == 0 && count == 1)
    {
        emergency_stop_latched = false;
        Serial.println("OK: RESETSTOP");
        return;
    }
    if (emergency_stop_latched && strcmp(args[0], "GETPOS") != 0)
    {
        Serial.println(F("ERROR: emergency stop latched; send RESETSTOP"));
        return;
    }

    if (strcmp(args[0], "GETPOS") == 0 && count == 1)
    {
        trk0.update(as5600.readAngle());
        trk1.update(as5601.readAngle());
        forwardKinematics(trk0.angle(), trk1.angle(), gy, gz);
        Serial.print("POS:");
        Serial.print(gx, 3);
        Serial.print(",");
        Serial.print(gy, 3);
        Serial.print(",");
        Serial.print(gz, 3);
        Serial.print(",");
        Serial.print(trk0.angle(), 3);
        Serial.print(",");
        Serial.println(trk1.angle(), 3);
        Serial.println("OK: GETPOS");
    }
    else if (strcmp(args[0], "MOVE") == 0)
    {
        if (count != 4 && count != 5)
        {
            Serial.println("ERROR: MOVE x y z [feed]");
            return;
        }

        double x, y, z, feed = 60.0;

        if (!parseNumber(args[1], x) ||
            !parseNumber(args[2], y) ||
            !parseNumber(args[3], z) ||
            (count == 5 && !parseNumber(args[4], feed)) ||
            feed <= 0)
        {
            Serial.println("ERROR: invalid MOVE arguments");
            return;
        }

        if (!x_homed)
        {
            Serial.println(F("ERROR: X not homed; send HOME first"));
            return;
        }
        move(x, y, z, feed);
        if (command_aborted)
            return;
        Serial.println("OK: MOVE");
    }

    else if (strcmp(args[0], "LINK") == 0)
    {
        if (count != 3)
        {
            Serial.println("ERROR: LINK angle0 angle1");
            return;
        }

        double a0, a1;

        if (!parseNumber(args[1], a0) ||
            !parseNumber(args[2], a1))
        {
            Serial.println("ERROR: invalid LINK arguments");
            return;
        }

        set_link(a0, a1);
        if (command_aborted)
            return;
        Serial.println("OK: LINK");
    }

    else if (strcmp(args[0], "AXIS0") == 0)
    {
        if (count != 2)
        {
            Serial.println("ERROR: AXIS0 angle");
            return;
        }

        double angle;

        if (!parseNumber(args[1], angle))
        {
            Serial.println("ERROR: invalid angle");
            return;
        }

        moveAxis0Only(angle);
        if (command_aborted)
            return;
        Serial.println("OK: AXIS0");
    }

    else if (strcmp(args[0], "AXIS1") == 0)
    {
        if (count != 2)
        {
            Serial.println("ERROR: AXIS1 angle");
            return;
        }
        double angle;
        if (!parseNumber(args[1], angle))
        {
            Serial.println("ERROR: invalid angle");
            return;
        }
        moveAxis1Only(angle);
        if (command_aborted)
            return;
        Serial.println("OK: AXIS1");
    }

    else if (strcmp(args[0], "MOVEX") == 0)
    {
        if (count != 2 && count != 3)
        {
            Serial.println("ERROR: MOVEX x [feed]");
            return;
        }
        double x, feed = 60.0;
        if (!parseNumber(args[1], x) ||
            (count == 3 && !parseNumber(args[2], feed)) ||
            feed <= 0)
        {
            Serial.println("ERROR: invalid MOVEX arguments");
            return;
        }
        // Отдельное движение X: IK не нужен, суставные оси не задействуются.
        moveXOnly(x, feed);
        if (command_aborted)
            return;
        if (fabs(gx - x) < 1e-6)
            Serial.println("OK: MOVEX");
    }

    else if (strcmp(args[0], "HOLD") == 0)
    {
        if (count != 3)
        {
            Serial.println("ERROR: HOLD angle0 angle1");
            return;
        }
        double a0, a1;
        if (!parseNumber(args[1], a0) || !parseNumber(args[2], a1))
        {
            Serial.println("ERROR: invalid HOLD angles");
            return;
        }
        hold_target0 = a0;
        hold_target1 = a1;

        // PID gains: without kp both controllers output zero,
        // so the motors never move toward the requested angles.
        hold_pid0.kp = 80.0;
        hold_pid1.kp = 80.0;
        hold_pid0.ki = 0.0;
        hold_pid1.ki = 0.0;
        hold_pid0.kd = 0.0;
        hold_pid1.kd = 0.0;

        hold_pid0.reset();
        hold_pid1.reset();
        hold_prev_us = micros();
        hold_active = true;
        Serial.println("OK: HOLD started");
    }
    else if (strcmp(args[0], "STOPHOLD") == 0 && count == 1)
    {
        hold_active = false;
        step1.stop();
        step2.stop();
        hold_pid0.reset();
        hold_pid1.reset();
        Serial.println("OK: HOLD stopped");
    }

    else if (strcmp(args[0], "MAGNET") == 0 && count == 1)
    {
        magnet_streaming = true;
        magnet_stream_last_ms = 0;
        Serial.println("Показания датчиков: поток запущен. Для остановки отправьте STOPMAGNET.");
    }
    else if (strcmp(args[0], "STOPMAGNET") == 0 && count == 1)
    {
        magnet_streaming = false;
        Serial.println("Поток показаний остановлен.");
    }

    else if (strcmp(args[0], "GRAB") == 0 && count == 1)
    {
        grab();
        Serial.println("OK: GRAB");
    }

    else if (strcmp(args[0], "RELEASE") == 0 && count == 1)
    {
        release();
        Serial.println("OK: RELEASE");
    }

    else if (strcmp(args[0], "TOGGLE") == 0 && count == 1)
    {
        togleMag();
        Serial.println("OK: TOGGLE");
    }

    else if ((strcmp(args[0], "HOME") == 0 || strcmp(args[0], "CALIB") == 0) && count == 1)
    {
        if (calib0())
            Serial.println("OK: HOME");
    }
    else if (strcmp(args[0], "LED_ON") == 0 && count == 1)
    {
        digitalWrite(LED_PIN, HIGH);
        Serial.println("OK: LED_ON");
    }
    else if (strcmp(args[0], "LED_OFF") == 0 && count == 1)
    {
        digitalWrite(LED_PIN, LOW);
        Serial.println("OK: LED_OFF");
    }

    else
    {
        Serial.print("ERROR: unknown command: ");
        Serial.println(args[0]);
    }
}

void readSerialCommands()
{
    static char buffer[128];
    static uint8_t index = 0;

    while (Serial.available())
    {
        char c = Serial.read();

        if ((uint8_t)c == 0x03)
        {
            index = 0;
            while (Serial.available())
                Serial.read();
            if (!emergency_stop_latched)
                triggerEmergencyStop();
            else
                command_aborted = true;
            continue;
        }

        if (c == '\n' || c == '\r')
        {
            if (index > 0)
            {
                buffer[index] = '\0';
                processSerialCommand(buffer);
                index = 0;
            }
        }
        else if (index < sizeof(buffer) - 1)
        {
            buffer[index++] = c;
        }
        else
        {
            index = 0;
            Serial.println("ERROR: command too long");
        }
    }
}

// ============================================================
// Blocking hold: постоянно корректирует оба сустава к цели
// Возврат: по timeout_ms (если > 0) или по любому байту из Serial
//          (позволяет прервать HOLD, отправив что угодно)
// ============================================================
void hold_link_blocking(double target_ang0, double target_ang1,
                        uint32_t timeout_ms = 0)
{
    PID p0, p1;
    p0.kp = 80;
    p0.ki = 20;
    p0.kd = 10;
    p0.i_limit = 500;
    p1.kp = 80;
    p1.ki = 20;
    p1.kd = 10;
    p1.i_limit = 500;

    uint32_t t_prev_us = micros();
    uint32_t t_start_ms = millis();

    while (true)
    {
        if (pollEmergencyStop())
            break;

        step1.poll();
        step2.poll();
        step3.poll();

        trk0.update(as5600.readAngle());
        trk1.update(as5601.readAngle());

        uint32_t now_us = micros();
        double dt = (now_us - t_prev_us) * 1e-6;
        t_prev_us = now_us;

        double a0w = wrap180(trk0.angle());
        double a1w = wrap180(trk1.angle());

        // sat_limit передаём — иначе антивиндап в PID::calc не работает
        p0.calc(target_ang0, a0w, dt, VMAX_M0);
        p1.calc(target_ang1, a1w, dt, VMAX_M1);

        step1.set_speed(constrain(p0.u, -VMAX_M0, VMAX_M0));
        step2.set_speed(constrain(p1.u, -VMAX_M1, VMAX_M1));

        // Прерывание по вводу с консоли (любой байт)
        if (Serial.available())
        {
            while (Serial.available())
                Serial.read();
            break;
        }

        if (timeout_ms > 0 && (millis() - t_start_ms) > timeout_ms)
            break;
    }

    step1.stop();
    step2.stop();
}

// Захватить текущую позу и держать её
void hold_current(uint32_t timeout_ms = 0)
{
    trk0.update(as5600.readAngle());
    trk1.update(as5601.readAngle());
    hold_link_blocking(wrap180(trk0.angle()),
                       wrap180(trk1.angle()),
                       timeout_ms);
}

// Неблокирующий PID-контур удержания: команды Serial продолжают читаться.
void updateHold()
{
    if (!hold_active)
        return;

    step1.poll();
    step2.poll();
    step3.poll();
    trk0.update(as5600.readAngle());
    trk1.update(as5601.readAngle());

    uint32_t now_us = micros();
    double dt = (now_us - hold_prev_us) * 1e-6;
    hold_prev_us = now_us;

    double a0 = wrap180(trk0.angle());
    double a1 = wrap180(trk1.angle());
    hold_pid0.calc(hold_target0, a0, dt, VMAX_M0);
    hold_pid1.calc(hold_target1, a1, dt, VMAX_M1);

    step1.set_speed(constrain(hold_pid0.u, -VMAX_M0, VMAX_M0));
    step2.set_speed(constrain(hold_pid1.u, -VMAX_M1, VMAX_M1));
}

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

    step2.PIN_DIR = 19;
    step2.PIN_STEP = 20;
    pinMode(step2.PIN_DIR, OUTPUT);
    pinMode(step2.PIN_STEP, OUTPUT);
    digitalWrite(step2.PIN_DIR, LOW);
    digitalWrite(step2.PIN_STEP, LOW);

    step3.PIN_DIR = 16;
    step3.PIN_STEP = 17;
    pinMode(step3.PIN_DIR, OUTPUT);
    pinMode(step3.PIN_STEP, OUTPUT);
    digitalWrite(step3.PIN_DIR, LOW);
    digitalWrite(step3.PIN_STEP, LOW);

    pinMode(14, OUTPUT);
    pinMode(15, OUTPUT);
    pinMode(0, INPUT_PULLUP);
    x_homed = false;
    digitalWrite(15, LOW);

    // hold_link_blocking(20, -40);

    // step3.move_steps(mmtostepx(120), 4000);
    // while (step3.is_moving())
    // {
    //     step3.poll();
    // }
    // x_position = 120.0;
    // set_link(120, -86);

    // move(40, 275, 20);
    // move(40, 275, -10);
    // grab();
    // move(40, 275, 20);
    // move(220, 165, 20);
    // move(220, 165, 0);
    // release();
    // move(220, 165, 20);
    // calib0();
}

void loop()
{
    readSerialCommands();
    updateHold();

    if (magnet_streaming)
    {
        uint32_t now = millis();
        if (now - magnet_stream_last_ms >= 100) // 10 Гц
        {
            magnet_stream_last_ms = now;
            trk0.update(as5600.readAngle());
            trk1.update(as5601.readAngle());

            Serial.print("A0: ");
            Serial.print(trk0.angle(), 2);
            Serial.print(" deg | A1: ");
            Serial.print(trk1.angle(), 2);
            Serial.println(" deg");
        }
    }
}