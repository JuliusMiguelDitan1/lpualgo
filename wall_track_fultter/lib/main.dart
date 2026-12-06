// WattTrack - methodology implemented in Flutter (no extra packages).
// Replace lib/main.dart with this file.  Data is kept in memory; each class
// below mirrors a table in the ER diagram (appliances, usage_logs, alerts,
// forecasts, household_settings).  Run `flutter run`.
import 'dart:math';

import 'package:material_ui/material_ui.dart';

const int kCycleDays = 30; // one billing cycle: Day 1 to Day 30
const int kSampleDays =
    30; // sample dataset logs Day 1-30 so the Days 16-30 test set exists

void main() => runApp(const WattTrackApp());

// ===================== DATASET (tables) =====================
class Appliance {
  Appliance(this.id, this.name, this.wattage);
  final int id;
  final String name;
  final int wattage; // appliances.wattage
}

class UsageLog {
  UsageLog(
    this.id,
    this.applianceId,
    this.day,
    this.hoursUsed,
    this.kwhConsumed,
  );
  final int id,
      applianceId,
      day; // day = day number in the 30-day cycle (usage_date)
  final double hoursUsed, kwhConsumed;
}

class AppAlert {
  AppAlert(this.id, this.message, this.triggeredAt);
  final int id;
  final String message;
  final DateTime triggeredAt;
  bool isRead = false;
}

class Forecast {
  Forecast(this.billingMonth, this.predictedKwh, this.generatedAt);
  final String billingMonth; // e.g. 2026-12
  final double predictedKwh;
  final DateTime generatedAt;
}

class AppUser {
  AppUser(this.id, this.fullName, this.email, this.passwordHash); // users table
  final int id;
  final String fullName, email, passwordHash;
  final DateTime createdAt = DateTime.now();
}

/// DEMO ONLY: a tiny non-cryptographic hash so no plain password is stored.
/// In a real app hash on a server with bcrypt/argon2 and never in the client.
String hashPassword(String p) {
  var a = 7, b = 13;
  for (final c in p.codeUnits) {
    a = (a * 31 + c) & 0x7fffffff;
    b = (b * 37 + c + a) & 0x7fffffff;
  }
  return a.toRadixString(16).padLeft(8, '0') +
      b.toRadixString(16).padLeft(8, '0');
}

class AuthStore {
  AuthStore() {
    users.add(
      AppUser(_next++, 'Juan Dela Cruz', demoEmail, hashPassword(demoPassword)),
    );
  }
  static const demoEmail = 'juan@example.com', demoPassword = 'watttrack123';
  int _next = 1;
  final users = <AppUser>[];

  ({AppUser? user, String? error}) register(
    String name,
    String email,
    String pass,
  ) {
    final e = email.trim().toLowerCase();
    if (name.trim().isEmpty) {
      return (user: null, error: 'Enter your full name.');
    }
    if (!RegExp(r'^[^@\s]+@[^@\s]+\.[^@\s]+$').hasMatch(e)) {
      return (user: null, error: 'Enter a valid email address.');
    }
    if (pass.length < 6) {
      return (user: null, error: 'Password must be at least 6 characters.');
    }
    if (users.any((u) => u.email == e)) {
      return (user: null, error: 'That email is already registered.');
    }
    final u = AppUser(_next++, name.trim(), e, hashPassword(pass));
    users.add(u);
    return (user: u, error: null);
  }

  ({AppUser? user, String? error}) login(String email, String pass) {
    final e = email.trim().toLowerCase();
    for (final u in users) {
      if (u.email == e && u.passwordHash == hashPassword(pass)) {
        return (user: u, error: null);
      }
    }
    return (user: null, error: 'Incorrect email or password.');
  }
}

// ===================== DATA PREPROCESSING =====================
class Preprocess {
  /// Unit conversion: watts / 1000 x hours = kWh.
  static double toKwh(int wattage, double hours) => wattage / 1000 * hours;

  /// Daily aggregation: logs on the same day are summed into one daily kWh.
  static Map<int, double> dailyTotals(List<UsageLog> logs) {
    final m = <int, double>{};
    for (final l in logs) {
      m[l.day] = (m[l.day] ?? 0) + l.kwhConsumed;
    }
    return m;
  }

  /// Feature formatting: (X, Y) pairs, X = day number, Y = cumulative kWh
  /// from Day 1 up to the last logged day (days with no log add 0).
  static List<Offset> features(Map<int, double> daily) {
    final last = daily.isEmpty ? 0 : daily.keys.reduce(max);
    var cum = 0.0;
    return [
      for (var d = 1; d <= last; d++)
        Offset(d.toDouble(), cum += daily[d] ?? 0),
    ];
  }
}

// ===================== FORECASTING MODEL: simple linear regression =====================
class Fit {
  Fit(this.b0, this.b1, this.r2);
  final double b0, b1, r2;
  double at(double x) => b0 + b1 * x;
}

/// Ordinary least squares: y = b0 + b1 x
Fit? fitLine(List<Offset> p) {
  final n = p.length;
  if (n < 2) return null;
  final mx = p.fold(0.0, (s, o) => s + o.dx) / n,
      my = p.fold(0.0, (s, o) => s + o.dy) / n;
  double sxx = 0, sxy = 0, syy = 0;
  for (final o in p) {
    sxx += (o.dx - mx) * (o.dx - mx);
    sxy += (o.dx - mx) * (o.dy - my);
    syy += (o.dy - my) * (o.dy - my);
  }
  if (sxx == 0) return null;
  final b1 = sxy / sxx;
  return Fit(my - b1 * mx, b1, syy == 0 ? 1 : sxy * sxy / (sxx * syy));
}

// ===================== MODEL EVALUATION =====================
class EvalResult {
  EvalResult(this.mae, this.rmse, this.r2, this.avgMs);
  final double mae, rmse, r2, avgMs;
}

/// Train on Days 1-15, test on Days 16-30; returns MAE, RMSE, test R^2 and
/// the average fitting runtime over 1,000 runs. Needs the full 30 days.
EvalResult? evaluateWattTrack(List<Offset> all30Days) {
  if (all30Days.length < 30) return null; // not enough days to split 15/15
  // 1. Train on Days 1-15, test on Days 16-30
  final train = all30Days.sublist(0, 15);
  final test = all30Days.sublist(15, 30);

  final fit = fitLine(train);
  if (fit == null) {
    debugPrint('Not enough data points to fit.');
    return null;
  }

  // 2. Compute MAE, RMSE, and R^2 on the test set
  final n = test.length;
  final meanY = test.fold(0.0, (s, p) => s + p.dy) / n;

  double sumAbsErr = 0;
  double sumSqErr = 0;
  double sumTotSq = 0;

  for (final p in test) {
    final yHat = fit.b1 * p.dx + fit.b0;
    final err = p.dy - yHat;
    sumAbsErr += err.abs();
    sumSqErr += err * err;
    sumTotSq += (p.dy - meanY) * (p.dy - meanY);
  }

  final mae = sumAbsErr / n;
  final rmse = sqrt(sumSqErr / n);
  final r2Test = sumTotSq == 0 ? 1.0 : 1.0 - (sumSqErr / sumTotSq);

  // 3. Measure average runtime over 1,000 runs
  const runs = 1000;
  final sw = Stopwatch()..start();
  for (var i = 0; i < runs; i++) {
    fitLine(all30Days);
  }
  sw.stop();
  final avgMs = sw.elapsedMicroseconds / 1000.0 / runs;

  debugPrint('MAE (kWh): ${mae.toStringAsFixed(4)}');
  debugPrint('RMSE (kWh): ${rmse.toStringAsFixed(4)}');
  debugPrint('Test R^2: ${r2Test.toStringAsFixed(4)}');
  debugPrint('Avg Runtime (ms): ${avgMs.toStringAsFixed(4)}');
  return EvalResult(mae, rmse, r2Test, avgMs);
}

// ===================== APP STATE (Register / Limit / Log / Alerts / Forecast) =====================
class WattStore extends ChangeNotifier {
  int _id = 1;
  final appliances = <Appliance>[];
  final logs = <UsageLog>[];
  final alerts = <AppAlert>[];
  double limitKwh = 300; // household_settings.monthly_limit_kwh
  Forecast? forecast;
  Fit? fit;
  final cycleStart = DateTime.now();

  double get totalKwh => logs.fold(0.0, (s, l) => s + l.kwhConsumed);
  int get unread => alerts.where((a) => !a.isRead).length;
  String get month =>
      '${cycleStart.year}-${cycleStart.month.toString().padLeft(2, '0')}';
  List<Offset> get features =>
      Preprocess.features(Preprocess.dailyTotals(logs));

  /// Register Appliances (name & wattage) with input validation.
  String? addAppliance(String name, int? watts) {
    if (name.trim().isEmpty) return 'Enter an appliance name.';
    if (watts == null || watts <= 0) {
      return 'Wattage must be a positive number.';
    }
    appliances.add(Appliance(_id++, name.trim(), watts));
    notifyListeners();
    return null;
  }

  void removeAppliance(int id) {
    appliances.removeWhere((a) => a.id == id);
    logs.removeWhere((l) => l.applianceId == id);
    _recompute();
    notifyListeners();
  }

  /// Set Monthly kWh Limit.
  String? setLimit(double? v) {
    if (v == null || v <= 0) return 'The limit must be a positive number.';
    limitKwh = v;
    notifyListeners();
    return null;
  }

  /// Input Daily Appliance Usage (Hours): validate, convert to kWh, store,
  /// raise an alert if the cumulative total passes the limit, refit the model.
  String? logUsage(int applianceId, int day, double? hours) {
    if (hours == null || hours <= 0) return 'Hours must be a positive number.';
    if (hours > 24) return 'A single daily entry cannot exceed 24 hours.';
    final already = logs
        .where((l) => l.applianceId == applianceId && l.day == day)
        .fold(0.0, (s, l) => s + l.hoursUsed);
    if (already + hours > 24) {
      return 'That appliance would pass 24 hours on Day $day.';
    }
    final a = appliances.firstWhere((a) => a.id == applianceId);
    final before = totalKwh;
    logs.add(
      UsageLog(
        _id++,
        applianceId,
        day,
        hours,
        Preprocess.toKwh(a.wattage, hours),
      ),
    );
    if (before <= limitKwh && totalKwh > limitKwh) {
      alerts.insert(
        0,
        AppAlert(
          _id++,
          'Day $day: your cumulative use reached ${totalKwh.toStringAsFixed(1)} kWh, past your ${limitKwh.toStringAsFixed(0)} kWh limit.',
          DateTime.now(),
        ),
      );
    }
    _recompute();
    notifyListeners();
    return null;
  }

  void markRead(AppAlert a) {
    a.isRead = true;
    notifyListeners();
  }

  void _recompute() {
    fit = fitLine(features);
    forecast = fit == null
        ? null
        : Forecast(
            month,
            max(0, fit!.at(kCycleDays.toDouble())),
            DateTime.now(),
          );
  }

  /// Sample dataset: a typical household's common appliances with realistic watts and daily hours.
  void loadSample() {
    appliances.clear();
    logs.clear();
    alerts.clear();
    limitKwh = 280;
    const items = [
      ('Air conditioner', 1200, 6.0),
      ('Refrigerator', 150, 8.0),
      ('Electric fan', 60, 10.0),
      ('Television', 100, 5.0),
      ('Lightbulbs', 60, 6.0),
    ];
    final r = Random(1);
    for (final it in items) {
      final a = Appliance(_id++, it.$1, it.$2);
      appliances.add(a);
      for (var d = 1; d <= kSampleDays; d++) {
        final h =
            (min(24.0, it.$3 * (0.8 + 0.4 * r.nextDouble())) * 100).round() /
            100;
        logs.add(UsageLog(_id++, a.id, d, h, Preprocess.toKwh(a.wattage, h)));
      }
    }
    _recompute();
    notifyListeners();
  }
}

// ===================== USER INTERFACE (frontend) =====================
class WattTrackApp extends StatelessWidget {
  const WattTrackApp({super.key});
  @override
  Widget build(BuildContext context) {
    ThemeData t(Brightness b) => ThemeData(
      useMaterial3: true,
      colorSchemeSeed: const Color(0xFF0D7A85),
      brightness: b,
    );
    return MaterialApp(
      title: 'WattTrack',
      theme: t(Brightness.light),
      darkTheme: t(Brightness.dark),
      home: const AuthGate(),
    );
  }
}

// ---------- Sign in gate: login first, then the main app ----------
class AuthGate extends StatefulWidget {
  const AuthGate({super.key});
  @override
  State<AuthGate> createState() => _AuthGateState();
}

class _AuthGateState extends State<AuthGate> {
  final auth = AuthStore();
  final stores = <int, WattStore>{};
  AppUser? user;

  WattStore _storeFor(AppUser u) => stores.putIfAbsent(u.id, () {
    final s = WattStore();
    if (u.email == AuthStore.demoEmail) {
      s.loadSample(); // demo account starts with the sample dataset
    }
    return s;
  });

  @override
  void dispose() {
    for (final s in stores.values) {
      s.dispose();
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final u = user;
    if (u == null) {
      return LoginPage(auth: auth, onSignedIn: (x) => setState(() => user = x));
    }
    return Shell(
      key: ValueKey(u.id),
      user: u,
      store: _storeFor(u),
      onLogout: () => setState(() => user = null),
    );
  }
}

class LoginPage extends StatefulWidget {
  const LoginPage({super.key, required this.auth, required this.onSignedIn});
  final AuthStore auth;
  final void Function(AppUser) onSignedIn;
  @override
  State<LoginPage> createState() => _LoginPageState();
}

class _LoginPageState extends State<LoginPage> {
  final nameC = TextEditingController(),
      emailC = TextEditingController(),
      passC = TextEditingController();
  bool register = false, hide = true;
  String? error;

  @override
  void dispose() {
    nameC.dispose();
    emailC.dispose();
    passC.dispose();
    super.dispose();
  }

  void _submit() {
    final r = register
        ? widget.auth.register(nameC.text, emailC.text, passC.text)
        : widget.auth.login(emailC.text, passC.text);
    if (r.user == null) {
      setState(() => error = r.error);
    } else {
      widget.onSignedIn(r.user!);
    }
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme, tt = Theme.of(context).textTheme;
    return Scaffold(
      body: Container(
        decoration: BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
            colors: [cs.primaryContainer, cs.surface],
          ),
        ),
        child: SafeArea(
          child: Center(
            child: SingleChildScrollView(
              padding: const EdgeInsets.all(24),
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 420),
                child: Column(
                  children: [
                    Container(
                      width: 76,
                      height: 76,
                      decoration: BoxDecoration(
                        color: cs.primary,
                        shape: BoxShape.circle,
                      ),
                      child: Icon(Icons.bolt, size: 46, color: cs.onPrimary),
                    ),
                    const SizedBox(height: 16),
                    Text(
                      'WattTrack',
                      style: tt.displaySmall?.copyWith(
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      'Smart appliance energy calculator and forecaster',
                      textAlign: TextAlign.center,
                      style: TextStyle(color: cs.onSurfaceVariant),
                    ),
                    const SizedBox(height: 24),
                    Card(
                      elevation: 3,
                      child: Padding(
                        padding: const EdgeInsets.all(20),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            SegmentedButton<bool>(
                              segments: const [
                                ButtonSegment(
                                  value: false,
                                  label: Text('Sign in'),
                                ),
                                ButtonSegment(
                                  value: true,
                                  label: Text('Create account'),
                                ),
                              ],
                              selected: {register},
                              onSelectionChanged: (v) => setState(() {
                                register = v.first;
                                error = null;
                              }),
                            ),
                            const SizedBox(height: 16),
                            if (register) ...[
                              TextField(
                                controller: nameC,
                                textCapitalization: TextCapitalization.words,
                                decoration: const InputDecoration(
                                  labelText: 'Full name',
                                  prefixIcon: Icon(Icons.person_outline),
                                  border: OutlineInputBorder(),
                                ),
                              ),
                              const SizedBox(height: 12),
                            ],
                            TextField(
                              controller: emailC,
                              keyboardType: TextInputType.emailAddress,
                              decoration: const InputDecoration(
                                labelText: 'Email',
                                prefixIcon: Icon(Icons.mail_outline),
                                border: OutlineInputBorder(),
                              ),
                            ),
                            const SizedBox(height: 12),
                            TextField(
                              controller: passC,
                              obscureText: hide,
                              onSubmitted: (_) => _submit(),
                              decoration: InputDecoration(
                                labelText: 'Password',
                                prefixIcon: const Icon(Icons.lock_outline),
                                border: const OutlineInputBorder(),
                                suffixIcon: IconButton(
                                  tooltip: hide
                                      ? 'Show password'
                                      : 'Hide password',
                                  icon: Icon(
                                    hide
                                        ? Icons.visibility_off
                                        : Icons.visibility,
                                  ),
                                  onPressed: () => setState(() => hide = !hide),
                                ),
                              ),
                            ),
                            if (error != null)
                              Padding(
                                padding: const EdgeInsets.only(top: 12),
                                child: Text(
                                  error!,
                                  style: TextStyle(
                                    color: cs.error,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                              ),
                            const SizedBox(height: 16),
                            FilledButton(
                              style: FilledButton.styleFrom(
                                padding: const EdgeInsets.symmetric(
                                  vertical: 14,
                                ),
                              ),
                              onPressed: _submit,
                              child: Text(
                                register ? 'Create account' : 'Sign in',
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(height: 16),
                    TextButton.icon(
                      icon: const Icon(Icons.science, size: 18),
                      label: const Text('Use demo account'),
                      onPressed: () => setState(() {
                        register = false;
                        emailC.text = AuthStore.demoEmail;
                        passC.text = AuthStore.demoPassword;
                        error = null;
                      }),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class Shell extends StatefulWidget {
  const Shell({
    super.key,
    required this.user,
    required this.store,
    required this.onLogout,
  });
  final AppUser user;
  final WattStore store;
  final VoidCallback onLogout;
  @override
  State<Shell> createState() => _ShellState();
}

class _ShellState extends State<Shell> {
  WattStore get store => widget.store;
  int tab = 0;
  String query = '';

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: store,
    builder: (context, _) => Scaffold(
      appBar: AppBar(
        titleSpacing: 12,
        title: Row(
          children: [
            const Text(
              'WattTrack',
              style: TextStyle(fontWeight: FontWeight.w800),
            ),
            const SizedBox(width: 16),
            Expanded(
              child: SizedBox(
                height: 40,
                child: TextField(
                  onChanged: (v) =>
                      setState(() => query = v.trim().toLowerCase()),
                  decoration: InputDecoration(
                    hintText: 'Search appliances, logs, alerts',
                    prefixIcon: const Icon(Icons.search),
                    isDense: true,
                    filled: true,
                    contentPadding: EdgeInsets.zero,
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(24),
                      borderSide: BorderSide.none,
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
      body: Row(
        children: [
          NavigationRail(
            selectedIndex: tab,
            onDestinationSelected: (i) => setState(() => tab = i),
            labelType: NavigationRailLabelType.all,
            minWidth: 76,
            leading: Padding(
              padding: const EdgeInsets.only(top: 8, bottom: 8),
              child: PopupMenuButton<String>(
                tooltip: 'Account',
                onSelected: (v) {
                  if (v == 'out') widget.onLogout();
                },
                itemBuilder: (_) => [
                  PopupMenuItem(
                    enabled: false,
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          widget.user.fullName,
                          style: const TextStyle(fontWeight: FontWeight.w700),
                        ),
                        Text(
                          widget.user.email,
                          style: const TextStyle(fontSize: 12),
                        ),
                      ],
                    ),
                  ),
                  const PopupMenuItem(
                    value: 'out',
                    child: Row(
                      children: [
                        Icon(Icons.logout),
                        SizedBox(width: 8),
                        Text('Sign out'),
                      ],
                    ),
                  ),
                ],
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    CircleAvatar(
                      child: Text(
                        widget.user.fullName.isEmpty
                            ? '?'
                            : widget.user.fullName[0].toUpperCase(),
                      ),
                    ),
                    const SizedBox(height: 2),
                    const Text(
                      'ACC',
                      style: TextStyle(
                        fontSize: 11,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ],
                ),
              ),
            ),
            destinations: [
              const NavigationRailDestination(
                icon: Icon(Icons.insights),
                label: Text('Dashboard'),
              ),
              const NavigationRailDestination(
                icon: Icon(Icons.devices),
                label: Text('Setup'),
              ),
              const NavigationRailDestination(
                icon: Icon(Icons.edit_calendar),
                label: Text('Log'),
              ),
              NavigationRailDestination(
                icon: Badge(
                  isLabelVisible: store.unread > 0,
                  label: Text('${store.unread}'),
                  child: const Icon(Icons.notifications),
                ),
                label: const Text('Alerts'),
              ),
            ],
          ),
          const VerticalDivider(width: 1),
          Expanded(
            child: [
              DashboardTab(store, query: query),
              SetupTab(store, query: query),
              LogTab(store, query: query),
              AlertsTab(store, query: query),
            ][tab],
          ),
        ],
      ),
    ),
  );
}

void _msg(BuildContext c, String? error, String ok) => ScaffoldMessenger.of(c)
  ..hideCurrentSnackBar()
  ..showSnackBar(SnackBar(content: Text(error ?? ok)));

// ---------- Setup: Register Appliances + Set Monthly kWh Limit ----------
class SetupTab extends StatefulWidget {
  const SetupTab(this.s, {super.key, this.query = ''});
  final String query;
  final WattStore s;
  @override
  State<SetupTab> createState() => _SetupTabState();
}

class _SetupTabState extends State<SetupTab> {
  final name = TextEditingController(),
      watts = TextEditingController(),
      limit = TextEditingController();

  @override
  void initState() {
    super.initState();
    limit.text = widget.s.limitKwh.toStringAsFixed(0);
  }

  @override
  void dispose() {
    name.dispose();
    watts.dispose();
    limit.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final s = widget.s;
    const numKb = TextInputType.numberWithOptions(decimal: true);
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Text(
          'Register appliance',
          style: Theme.of(context).textTheme.titleLarge,
        ),
        const SizedBox(height: 8),
        TextField(
          controller: name,
          decoration: const InputDecoration(
            labelText: 'Appliance name',
            border: OutlineInputBorder(),
          ),
        ),
        const SizedBox(height: 8),
        TextField(
          controller: watts,
          keyboardType: numKb,
          decoration: const InputDecoration(
            labelText: 'Wattage (W)',
            border: OutlineInputBorder(),
          ),
        ),
        const SizedBox(height: 8),
        FilledButton.icon(
          icon: const Icon(Icons.add),
          label: const Text('Add appliance'),
          onPressed: () {
            final err = s.addAppliance(name.text, int.tryParse(watts.text));
            if (err == null) {
              name.clear();
              watts.clear();
            }
            _msg(context, err, 'Appliance added.');
          },
        ),
        for (final a in s.appliances.where(
          (a) => a.name.toLowerCase().contains(widget.query),
        ))
          ListTile(
            contentPadding: EdgeInsets.zero,
            title: Text(a.name),
            subtitle: Text('${a.wattage} W'),
            trailing: IconButton(
              icon: const Icon(Icons.close),
              tooltip: 'Remove',
              onPressed: () => s.removeAppliance(a.id),
            ),
          ),
        const Divider(height: 32),
        Text(
          'Monthly kWh limit',
          style: Theme.of(context).textTheme.titleLarge,
        ),
        const SizedBox(height: 8),
        Row(
          children: [
            Expanded(
              child: TextField(
                controller: limit,
                keyboardType: numKb,
                decoration: const InputDecoration(
                  labelText: 'Limit (kWh)',
                  border: OutlineInputBorder(),
                ),
              ),
            ),
            const SizedBox(width: 8),
            FilledButton(
              onPressed: () => _msg(
                context,
                s.setLimit(double.tryParse(limit.text)),
                'Limit saved.',
              ),
              child: const Text('Save'),
            ),
          ],
        ),
        const Divider(height: 32),
        OutlinedButton.icon(
          icon: const Icon(Icons.science),
          label: const Text(
            'Load sample dataset (household, $kSampleDays days)',
          ),
          onPressed: () {
            s.loadSample();
            limit.text = s.limitKwh.toStringAsFixed(0);
          },
        ),
      ],
    );
  }
}

// ---------- Log usage: Input Daily Appliance Usage (Hours) ----------
class LogTab extends StatefulWidget {
  const LogTab(this.s, {super.key, this.query = ''});
  final String query;
  final WattStore s;
  @override
  State<LogTab> createState() => _LogTabState();
}

class _LogTabState extends State<LogTab> {
  int? appId;
  int day = 1;
  final hours = TextEditingController();

  @override
  void dispose() {
    hours.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final s = widget.s;
    if (s.appliances.isEmpty) {
      return const Center(child: Text('Register an appliance in Setup first.'));
    }
    final sel = s.appliances.any((a) => a.id == appId)
        ? appId!
        : s.appliances.first.id;
    final recent = s.logs.reversed
        .where(
          (l) => s.appliances
              .firstWhere((a) => a.id == l.applianceId)
              .name
              .toLowerCase()
              .contains(widget.query),
        )
        .take(12)
        .toList();
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Text('Log daily usage', style: Theme.of(context).textTheme.titleLarge),
        const SizedBox(height: 8),
        DropdownButtonFormField<int>(
          initialValue: sel,
          decoration: const InputDecoration(
            labelText: 'Appliance',
            border: OutlineInputBorder(),
          ),
          items: [
            for (final a in s.appliances)
              DropdownMenuItem(
                value: a.id,
                child: Text('${a.name} (${a.wattage} W)'),
              ),
          ],
          onChanged: (v) => setState(() => appId = v),
        ),
        const SizedBox(height: 8),
        Row(
          children: [
            Expanded(
              child: DropdownButtonFormField<int>(
                initialValue: day,
                decoration: const InputDecoration(
                  labelText: 'Day of cycle',
                  border: OutlineInputBorder(),
                ),
                items: [
                  for (var d = 1; d <= kCycleDays; d++)
                    DropdownMenuItem(value: d, child: Text('Day $d')),
                ],
                onChanged: (v) => setState(() => day = v ?? 1),
              ),
            ),
            const SizedBox(width: 8),
            Expanded(
              child: TextField(
                controller: hours,
                keyboardType: const TextInputType.numberWithOptions(
                  decimal: true,
                ),
                decoration: const InputDecoration(
                  labelText: 'Hours used',
                  border: OutlineInputBorder(),
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 8),
        FilledButton.icon(
          icon: const Icon(Icons.save),
          label: const Text('Log usage'),
          onPressed: () {
            final err = s.logUsage(sel, day, double.tryParse(hours.text));
            if (err == null) hours.clear();
            _msg(context, err, 'Usage logged.');
          },
        ),
        const SizedBox(height: 16),
        Text('Recent entries', style: Theme.of(context).textTheme.titleMedium),
        for (final l in recent)
          ListTile(
            dense: true,
            contentPadding: EdgeInsets.zero,
            title: Text(
              'Day ${l.day} - ${s.appliances.firstWhere((a) => a.id == l.applianceId).name}',
            ),
            trailing: Text(
              '${l.hoursUsed} h = ${l.kwhConsumed.toStringAsFixed(2)} kWh',
            ),
          ),
      ],
    );
  }
}

// ---------- Alerts ----------
class AlertsTab extends StatelessWidget {
  const AlertsTab(this.s, {super.key, this.query = ''});
  final String query;
  final WattStore s;
  @override
  Widget build(BuildContext context) {
    if (s.alerts.isEmpty) {
      return const Center(child: Text('No alerts. You are within your limit.'));
    }
    return ListView(
      children: [
        for (final a in s.alerts.where(
          (a) => a.message.toLowerCase().contains(query),
        ))
          ListTile(
            leading: Icon(
              Icons.warning_amber,
              color: a.isRead ? null : Theme.of(context).colorScheme.error,
            ),
            title: Text(
              a.message,
              style: TextStyle(fontWeight: a.isRead ? null : FontWeight.w700),
            ),
            subtitle: Text(a.triggeredAt.toString().substring(0, 16)),
            onTap: () => s.markRead(a),
          ),
      ],
    );
  }
}

// ---------- Dashboard: cumulative use, forecast, regression chart, ranking ----------
class DashboardTab extends StatelessWidget {
  const DashboardTab(this.s, {super.key, this.query = ''});
  final String query;
  final WattStore s;

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme, tt = Theme.of(context).textTheme;
    final total = s.totalKwh, limit = s.limitKwh, f = s.forecast;
    final ranked = [
      for (final a in s.appliances)
        if (a.name.toLowerCase().contains(query))
          (
            a,
            s.logs
                .where((l) => l.applianceId == a.id)
                .fold(0.0, (t, l) => t + l.kwhConsumed),
          ),
    ]..sort((x, y) => y.$2.compareTo(x.$2));
    final status = f == null
        ? 'Log at least 2 days of usage to see a forecast.'
        : f.predictedKwh > limit
        ? 'Projected to pass your limit by ${(f.predictedKwh - limit).toStringAsFixed(1)} kWh.'
        : 'On track: ${(limit - f.predictedKwh).toStringAsFixed(1)} kWh under your limit.';
    final bad = total > limit || (f != null && f.predictedKwh > limit);

    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  '${total.toStringAsFixed(1)} kWh used',
                  style: tt.headlineMedium?.copyWith(
                    fontWeight: FontWeight.w800,
                  ),
                ),
                Text('of your ${limit.toStringAsFixed(0)} kWh monthly limit'),
                const SizedBox(height: 8),
                LinearProgressIndicator(
                  minHeight: 10,
                  value: limit > 0 ? min(1.0, total / limit) : 0,
                  color: total > limit ? cs.error : null,
                ),
                const SizedBox(height: 12),
                Text(
                  f == null
                      ? 'End-of-month forecast: -'
                      : 'End-of-month forecast: ${f.predictedKwh.toStringAsFixed(1)} kWh (${f.billingMonth})',
                  style: tt.titleMedium,
                ),
                Text(
                  status,
                  style: TextStyle(
                    fontWeight: FontWeight.w700,
                    color: bad ? cs.error : Colors.green.shade700,
                  ),
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),
        Text('Linear regression forecast', style: tt.titleLarge),
        Text(
          'x = day number, y = cumulative kWh. The line is extended to Day $kCycleDays.',
          style: TextStyle(color: cs.onSurfaceVariant),
        ),
        Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 480, maxHeight: 230),
            child: AspectRatio(
              aspectRatio: 1.9,
              child: CustomPaint(
                painter: ChartPainter(s.features, s.fit, limit, cs),
              ),
            ),
          ),
        ),
        const SizedBox(height: 8),
        EvalCard(s),
        const SizedBox(height: 12),
        Text('High-consumption appliances', style: tt.titleLarge),
        for (var i = 0; i < ranked.length; i++)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 4),
            child: Row(
              children: [
                SizedBox(
                  width: 140,
                  child: Text(
                    '${i + 1}. ${ranked[i].$1.name}',
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                Expanded(
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(5),
                    child: LinearProgressIndicator(
                      minHeight: 10,
                      value: total > 0 ? ranked[i].$2 / total : 0,
                    ),
                  ),
                ),
                SizedBox(
                  width: 72,
                  child: Text(
                    '${ranked[i].$2.toStringAsFixed(1)} kWh',
                    textAlign: TextAlign.right,
                  ),
                ),
              ],
            ),
          ),
      ],
    );
  }
}

class EvalCard extends StatefulWidget {
  const EvalCard(this.s, {super.key});
  final WattStore s;
  @override
  State<EvalCard> createState() => _EvalCardState();
}

class _EvalCardState extends State<EvalCard> {
  EvalResult? res;
  String? note;

  void _run() {
    final pts = widget.s.features;
    final r = evaluateWattTrack(pts);
    setState(() {
      res = r;
      note = r == null
          ? 'Needs logs for all 30 days (you have ${pts.length}).'
          : null;
    });
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final r = res;
    Widget m(String label, String value) => Padding(
      padding: const EdgeInsets.only(right: 20, top: 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            value,
            style: const TextStyle(fontSize: 20, fontWeight: FontWeight.w800),
          ),
          Text(
            label,
            style: TextStyle(fontSize: 12, color: cs.onSurfaceVariant),
          ),
        ],
      ),
    );
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'Model evaluation',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            Text(
              'Trains on Days 1-15 and tests on Days 16-30.',
              style: TextStyle(color: cs.onSurfaceVariant),
            ),
            const SizedBox(height: 8),
            FilledButton.tonalIcon(
              icon: const Icon(Icons.speed),
              label: const Text('Run evaluation'),
              onPressed: _run,
            ),
            if (note != null)
              Padding(
                padding: const EdgeInsets.only(top: 8),
                child: Text(note!, style: TextStyle(color: cs.error)),
              ),
            if (r != null)
              Wrap(
                children: [
                  m('MAE (kWh)', r.mae.toStringAsFixed(4)),
                  m('RMSE (kWh)', r.rmse.toStringAsFixed(4)),
                  m('Test R\u00b2', r.r2.toStringAsFixed(4)),
                  m('Avg runtime (ms)', r.avgMs.toStringAsFixed(4)),
                ],
              ),
          ],
        ),
      ),
    );
  }
}

class ChartPainter extends CustomPainter {
  ChartPainter(this.pts, this.fit, this.limit, this.cs);
  final List<Offset> pts;
  final Fit? fit;
  final double limit;
  final ColorScheme cs;

  void _txt(
    Canvas c,
    String s,
    Offset o,
    Color col, {
    double fs = 11,
    int align = 0,
    bool bold = false,
  }) {
    final tp = TextPainter(
      text: TextSpan(
        text: s,
        style: TextStyle(
          fontSize: fs,
          color: col,
          fontWeight: bold ? FontWeight.w700 : null,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(
      c,
      Offset(
        o.dx - (align == 0 ? 0 : (align == 1 ? tp.width / 2 : tp.width)),
        o.dy - tp.height / 2,
      ),
    );
  }

  @override
  void paint(Canvas canvas, Size size) {
    final f = fit;
    final top =
        [
          limit,
          if (pts.isNotEmpty) pts.last.dy,
          if (f != null) f.at(kCycleDays.toDouble()),
        ].reduce(max) *
        1.1;
    final r = Rect.fromLTRB(44, 12, size.width - 12, size.height - 30);
    double X(double v) => r.left + v / kCycleDays * r.width;
    double Y(double v) => r.bottom - v / top * r.height;
    final grid = Paint()
      ..color = cs.outlineVariant
      ..style = PaintingStyle.stroke;
    canvas.drawRect(r, grid);
    for (var i = 0; i <= 4; i++) {
      final v = top * i / 4;
      canvas.drawLine(Offset(r.left, Y(v)), Offset(r.right, Y(v)), grid);
      _txt(
        canvas,
        v.toStringAsFixed(0),
        Offset(r.left - 6, Y(v)),
        cs.onSurfaceVariant,
        align: 2,
      );
    }
    for (var d = 0; d <= kCycleDays; d += 5) {
      _txt(
        canvas,
        '$d',
        Offset(X(d.toDouble()), r.bottom + 12),
        cs.onSurfaceVariant,
        align: 1,
      );
    }
    _txt(
      canvas,
      'day of cycle',
      Offset(r.center.dx, size.height - 6),
      cs.onSurface,
      align: 1,
    );
    canvas.save();
    canvas.clipRect(r);
    // limit line (dashed)
    final lp = Paint()
      ..color = cs.error
      ..strokeWidth = 2;
    for (var x = r.left; x < r.right; x += 12) {
      canvas.drawLine(
        Offset(x, Y(limit)),
        Offset(min(x + 6, r.right), Y(limit)),
        lp,
      );
    }
    if (f != null) {
      canvas.drawLine(
        Offset(X(1), Y(f.at(1))),
        Offset(X(kCycleDays.toDouble()), Y(f.at(kCycleDays.toDouble()))),
        Paint()
          ..color = cs.primary
          ..strokeWidth = 4
          ..strokeCap = StrokeCap.round,
      );
    }
    for (final p in pts) {
      canvas.drawCircle(
        Offset(X(p.dx), Y(p.dy)),
        3.5,
        Paint()..color = cs.onSurface,
      );
    }
    canvas.restore();
    _txt(canvas, 'limit', Offset(r.left + 6, Y(limit) - 8), cs.error);
    if (f != null) {
      final sign = f.b0 >= 0 ? '+' : '-';
      _txt(
        canvas,
        '\u0177 = ${f.b1.toStringAsFixed(2)}x $sign ${f.b0.abs().toStringAsFixed(2)}   R\u00b2 = ${f.r2.toStringAsFixed(2)}',
        Offset(r.left + 8, r.bottom - 14),
        Colors.purpleAccent.shade200,
        fs: 13,
        bold: true,
      );
    }
  }

  @override
  bool shouldRepaint(covariant ChartPainter old) => true;
}
