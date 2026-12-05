import 'dart:math';
import 'package:flutter/material.dart';

void main() => runApp(const WattTrackApp());

const int kDays = 30;

class WattTrackApp extends StatelessWidget {
  const WattTrackApp({super.key});
  @override
  Widget build(BuildContext context) {
    ThemeData t(Brightness b) => ThemeData(
        useMaterial3: true,
        colorSchemeSeed: const Color(0xFF0D7A85),
        brightness: b);
    return MaterialApp(
      title: 'WattTrack',
      theme: t(Brightness.light),
      darkTheme: t(Brightness.dark),
      themeMode: ThemeMode.system,
      home: const WattTrackPage(),
    );
  }
}

class Appliance {
  Appliance(this.id, String name, double watts, double hours)
      : nameC = TextEditingController(text: name),
        wattsC = TextEditingController(text: _s(watts)),
        hoursC = TextEditingController(text: _s(hours));
  final int id;
  final TextEditingController nameC, wattsC, hoursC;
  double get watts => double.tryParse(wattsC.text) ?? 0;
  double get hours => min(24, double.tryParse(hoursC.text) ?? 0);
  void dispose() {
    nameC.dispose();
    wattsC.dispose();
    hoursC.dispose();
  }

  static String _s(double v) => v == v.roundToDouble() ? v.toInt().toString() : v.toString();
}

class Result {
  Result(this.name, this.kwh, this.slope);
  final String name;
  final double kwh, slope;
}

double _gauss(Random r) => sqrt(-2 * log(1 - r.nextDouble())) * cos(2 * pi * r.nextDouble());

/// Supervised simple linear regression: kWh/month = b0 + b1 * hours/day,
/// trained on 60 simulated (hours, kWh) readings for one appliance.
({double b0, double b1}) trainAppliance(double watts, int seed) {
  final r = Random(seed);
  const n = 60;
  double sx = 0, sy = 0, sxy = 0, sxx = 0;
  for (var i = 0; i < n; i++) {
    final h = r.nextDouble() * 24;
    final y = watts * h * kDays / 1000 * (1 + _gauss(r) * 0.03);
    sx += h;
    sy += y;
    sxy += h * y;
    sxx += h * h;
  }
  final b1 = (n * sxy - sx * sy) / (n * sxx - sx * sx);
  return (b0: (sy - b1 * sx) / n, b1: b1);
}

class WattTrackPage extends StatefulWidget {
  const WattTrackPage({super.key});
  @override
  State<WattTrackPage> createState() => _WattTrackPageState();
}

class _WattTrackPageState extends State<WattTrackPage> {
  int _nextId = 0;
  late final List<Appliance> apps = [
    for (final a in const [
      ['Air conditioner', 1200.0, 6.0],
      ['Refrigerator', 100.0, 24.0],
      ['Ceiling fan', 60.0, 10.0],
      ['LED lights', 40.0, 6.0],
      ['Television', 100.0, 5.0],
      ['Washing machine', 500.0, 1.0],
      ['Rice cooker', 700.0, 1.0],
      ['Laptop', 60.0, 6.0],
    ])
      Appliance(_nextId++, a[0] as String, a[1] as double, a[2] as double)
  ];
  final rateC = TextEditingController(text: '12');
  final budgetC = TextEditingController(text: '3000');

  @override
  void dispose() {
    for (final a in apps) {
      a.dispose();
    }
    rateC.dispose();
    budgetC.dispose();
    super.dispose();
  }

  String f(double v, [int d = 1]) => v.toStringAsFixed(d);

  Widget numField(TextEditingController c, String label, {double? max}) => Expanded(
        child: TextField(
          controller: c,
          keyboardType: const TextInputType.numberWithOptions(decimal: true),
          decoration: InputDecoration(labelText: label, isDense: true, border: const OutlineInputBorder()),
          onChanged: (v) {
            final n = double.tryParse(v);
            if (max != null && n != null && n > max) {
              c.text = max.toString().replaceAll('.0', '');
              c.selection = TextSelection.collapsed(offset: c.text.length);
            }
            setState(() {});
          },
        ),
      );

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final rate = double.tryParse(rateC.text) ?? 0;
    final budget = double.tryParse(budgetC.text) ?? 0;

    final res = <Result>[];
    for (final a in apps) {
      final m = trainAppliance(a.watts, a.id + 7);
      final k = a.hours > 0 ? max(0.0, m.b0 + m.b1 * a.hours) : 0.0;
      res.add(Result(a.nameC.text.isEmpty ? 'Appliance' : a.nameC.text, k, m.b1));
    }
    final total = res.fold<double>(0, (s, r) => s + r.kwh);
    final bill = total * rate;
    final ranked = [...res]..sort((a, b) => b.kwh.compareTo(a.kwh));
    // Chart points: appliances ordered from lowest (rank 1) to highest use.
    final pts = res.where((r) => r.kwh > 0).toList()..sort((a, b) => a.kwh.compareTo(b.kwh));

    return Scaffold(
      appBar: AppBar(title: const Text('WattTrack', style: TextStyle(fontWeight: FontWeight.w800))),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Text('Appliance calculator', style: Theme.of(context).textTheme.titleLarge),
          const SizedBox(height: 8),
          for (var i = 0; i < apps.length; i++)
            Card(
              key: ValueKey(apps[i].id),
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Column(children: [
                  Row(children: [
                    Expanded(
                      child: TextField(
                        controller: apps[i].nameC,
                        decoration: const InputDecoration(labelText: 'Appliance', isDense: true, border: OutlineInputBorder()),
                        onChanged: (_) => setState(() {}),
                      ),
                    ),
                    IconButton(
                      tooltip: 'Remove',
                      icon: const Icon(Icons.close),
                      onPressed: () => setState(() => apps.removeAt(i).dispose()),
                    ),
                  ]),
                  const SizedBox(height: 8),
                  Row(children: [
                    numField(apps[i].wattsC, 'Watts'),
                    const SizedBox(width: 8),
                    numField(apps[i].hoursC, 'Hours/day', max: 24),
                    const SizedBox(width: 12),
                    SizedBox(
                      width: 96,
                      child: Column(crossAxisAlignment: CrossAxisAlignment.end, children: [
                        Text('${f(res[i].kwh)} kWh', style: const TextStyle(fontWeight: FontWeight.w700)),
                        Text('₱${f(res[i].kwh * rate, 0)} · slope ${f(res[i].slope, 2)}',
                            style: TextStyle(fontSize: 11, color: cs.onSurfaceVariant)),
                      ]),
                    ),
                  ]),
                ]),
              ),
            ),
          Align(
            alignment: Alignment.centerLeft,
            child: FilledButton.tonalIcon(
              icon: const Icon(Icons.add),
              label: const Text('Add appliance'),
              onPressed: () => setState(() => apps.add(Appliance(_nextId++, 'New appliance', 100, 1))),
            ),
          ),
          const SizedBox(height: 12),
          Row(children: [
            numField(rateC, 'Rate per kWh (₱)'),
            const SizedBox(width: 8),
            numField(budgetC, 'Monthly budget (₱)'),
          ]),
          const SizedBox(height: 16),
          Card(
            color: cs.primaryContainer,
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text('${f(total)} kWh/month', style: Theme.of(context).textTheme.headlineMedium?.copyWith(fontWeight: FontWeight.w800)),
                Text('₱${f(bill, 0)} per month', style: Theme.of(context).textTheme.titleLarge),
                if (budget > 0)
                  Padding(
                    padding: const EdgeInsets.only(top: 6),
                    child: Text(
                      bill <= budget
                          ? '₱${f(budget - bill, 0)} under your budget.'
                          : '₱${f(bill - budget, 0)} over your budget.',
                      style: TextStyle(fontWeight: FontWeight.w700, color: bill <= budget ? Colors.green.shade700 : cs.error),
                    ),
                  ),
              ]),
            ),
          ),
          const SizedBox(height: 16),
          Text('Highest consumers', style: Theme.of(context).textTheme.titleLarge),
          const SizedBox(height: 8),
          for (var i = 0; i < ranked.length; i++)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 4),
              child: Row(children: [
                SizedBox(width: 130, child: Text('${i + 1}. ${ranked[i].name}', overflow: TextOverflow.ellipsis)),
                Expanded(
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(5),
                    child: LinearProgressIndicator(minHeight: 10, value: total > 0 ? ranked[i].kwh / total : 0),
                  ),
                ),
                SizedBox(
                  width: 48,
                  child: Text('${f(total > 0 ? ranked[i].kwh / total * 100 : 0, 0)}%', textAlign: TextAlign.right),
                ),
              ]),
            ),
          if (ranked.isNotEmpty && ranked.first.kwh > 0)
            Padding(
              padding: const EdgeInsets.only(top: 8),
              child: Text(
                '${ranked.first.name} uses the most. One hour less per day saves about '
                '${f(ranked.first.slope)} kWh (₱${f(ranked.first.slope * rate, 0)}) a month.',
                style: TextStyle(color: cs.onSurfaceVariant),
              ),
            ),
          const SizedBox(height: 24),
          Text('Linear regression of your appliances', style: Theme.of(context).textTheme.titleLarge),
          const SizedBox(height: 4),
          Text(
            'Each dot is one of your appliances, ranked from lowest use (1) to highest use. '
            'Because the dots are ranked, the blue line always rises like a "/". '
            'Remove your top appliance and the last dot becomes your next-highest one, and the line refits.',
            style: TextStyle(color: cs.onSurfaceVariant),
          ),
          const SizedBox(height: 8),
          AspectRatio(
            aspectRatio: 1.35,
            child: CustomPaint(painter: RegPainter(pts, cs)),
          ),
          Text('Orange lines are residuals (actual minus predicted). The gray band is the 95% confidence interval.',
              style: TextStyle(fontSize: 12, color: cs.onSurfaceVariant)),
        ],
      ),
    );
  }
}

class RegPainter extends CustomPainter {
  RegPainter(this.pts, this.cs);
  final List<Result> pts;
  final ColorScheme cs;
  static const _t = <double>[0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086];
  double _tc(int df) => df <= 20 ? _t[df] : (df <= 30 ? 2.05 : 1.96);

  void _txt(Canvas c, String s, Offset o, double fs, Color col,
      {int align = 0, bool bold = false, double rot = 0}) {
    final tp = TextPainter(
      text: TextSpan(text: s, style: TextStyle(fontSize: fs, color: col, fontWeight: bold ? FontWeight.w700 : null)),
      textDirection: TextDirection.ltr,
    )..layout();
    c.save();
    c.translate(o.dx, o.dy);
    if (rot != 0) c.rotate(rot);
    final dx = align == 0 ? 0.0 : (align == 1 ? -tp.width / 2 : -tp.width);
    tp.paint(c, Offset(dx, -tp.height / 2));
    c.restore();
  }

  @override
  void paint(Canvas canvas, Size size) {
    final n = pts.length;
    if (n < 3) {
      _txt(canvas, 'Add at least 3 appliances to draw the regression.', Offset(size.width / 2, size.height / 2), 14, cs.onSurfaceVariant, align: 1);
      return;
    }
    // x = rank (1 = lowest use ... n = highest use), y = kWh/month
    final ys = [for (final p in pts) p.kwh];
    // Regression through the origin: 0 appliances ranked = 0 kWh, so the
    // line starts at (0, 0) in the bottom-left corner.  ŷ = b1 * x
    const b0 = 0.0;
    double sxx = 0, sxy = 0;
    for (var i = 0; i < n; i++) {
      sxx += (i + 1.0) * (i + 1.0);
      sxy += (i + 1.0) * ys[i];
    }
    final b1 = sxy / sxx;
    double sse = 0;
    for (var i = 0; i < n; i++) {
      final e = ys[i] - b1 * (i + 1);
      sse += e * e;
    }
    final s = sqrt(sse / (n - 1)), tc = _tc(n - 1);
    final band = <List<double>>[];
    for (var i = 0; i <= 40; i++) {
      final x = n * i / 40, yh = b1 * x;
      final d = tc * s * x / sqrt(sxx); // band fans out from the origin
      band.add([x, yh, yh - d, yh + d]);
    }
    const ylo = 0.0; // y axis starts at 0 in the bottom-left corner
    final yhi = max(ys.reduce(max), b0 + b1 * n) * 1.1;
    const xlo = 0.0; // x axis starts at 0 in the bottom-left corner
    final xhi = n + 0.5;
    final r = Rect.fromLTRB(46, 12, size.width - 12, size.height - 38);
    double X(double v) => r.left + (v - xlo) / (xhi - xlo) * r.width;
    double Y(double v) => r.bottom - (v - ylo) / (yhi - ylo) * r.height;

    final grid = Paint()..color = cs.outlineVariant..strokeWidth = 1;
    canvas.drawRect(r, grid..style = PaintingStyle.stroke);
    for (var i = 0; i <= 4; i++) {
      final v = ylo + (yhi - ylo) * i / 4;
      canvas.drawLine(Offset(r.left, Y(v)), Offset(r.right, Y(v)), grid);
      _txt(canvas, v.toStringAsFixed(0), Offset(r.left - 6, Y(v)), 11, cs.onSurfaceVariant, align: 2);
    }
    final step = (n / 10).ceil();
    for (var i = 0; i <= n; i += step) {
      _txt(canvas, '$i', Offset(X(i.toDouble()), r.bottom + 12), 11, cs.onSurfaceVariant, align: 1);
    }
    _txt(canvas, 'x: rank (1 = lowest use, highest use on the right)', Offset(r.center.dx, size.height - 8), 12, cs.onSurface, align: 1);
    _txt(canvas, 'y: kWh/month', Offset(12, r.center.dy), 12, cs.onSurface, align: 1, rot: -pi / 2);

    canvas.save();
    canvas.clipRect(r); // anything below 0 or above the box is cut off
    final bandPath = Path()..moveTo(X(band.first[0]), Y(band.first[3]));
    for (final b in band) {
      bandPath.lineTo(X(b[0]), Y(b[3]));
    }
    for (final b in band.reversed) {
      bandPath.lineTo(X(b[0]), Y(b[2]));
    }
    canvas.drawPath(bandPath.._close(), Paint()..color = cs.onSurface.withAlpha(40));

    final resid = Paint()..color = Colors.orange..strokeWidth = 1.5;
    for (var i = 0; i < n; i++) {
      canvas.drawLine(Offset(X(i + 1.0), Y(ys[i])), Offset(X(i + 1.0), Y(b0 + b1 * (i + 1))), resid);
    }
    canvas.drawLine(
      Offset(X(0), Y(0)),
      Offset(X(n.toDouble()), Y(b0 + b1 * n)),
      Paint()..color = cs.primary..strokeWidth = 4..strokeCap = StrokeCap.round,
    );
    for (var i = 0; i < n; i++) {
      final o = Offset(X(i + 1.0), Y(ys[i]));
      canvas.drawCircle(o, 4.5, Paint()..color = cs.onSurface);
      final right = i == n - 1 || o.dx > r.right - 90;
      _txt(canvas, pts[i].name, Offset(o.dx + (right ? -8 : 8), o.dy - 9), 10, cs.onSurfaceVariant, align: right ? 2 : 0);
    }
    canvas.restore();
    _txt(canvas, 'ŷ = ${b1.toStringAsFixed(2)}x',
        Offset(r.left + 12, r.top + 22), 20, Colors.purpleAccent.shade200, bold: true);
  }

  @override
  bool shouldRepaint(covariant RegPainter old) => true;
}

extension on Path {
  Path _close() {
    close();
    return this;
  }
}