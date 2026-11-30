import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

void main() => runApp(const MyApp());

class MyApp extends StatelessWidget {
  const MyApp({super.key});
  @override
  Widget build(BuildContext context) => const MaterialApp(
        debugShowCheckedModeBanner: false,
        home: HomeScreen(),
      );
}

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});
  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class Detection {
  final Rect box;
  final double score;
  final int classId;
  Detection(this.box, this.score, this.classId);
}

class _HomeScreenState extends State<HomeScreen> {
  Interpreter? _interpreter;
  img.Image? _resultImage;
  String _status = "جاري تحميل الموديل...";
  String _stats = "";
  bool _busy = false;

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  Future<void> _loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset('assets/models/best_int8.tflite');
      setState(() => _status = "الموديل جاهز ✅\nاختر صورة كلاش رويال");
    } catch (e) {
      setState(() => _status = "خطأ في الموديل: $e");
    }
  }

  Future<void> _pickAndDetect() async {
    if (_busy) return;
    setState(() => _busy = true);

    try {
      final picker = ImagePicker();
      final XFile? file = await picker.pickImage(source: ImageSource.gallery);
      if (file == null) {
        setState(() => _busy = false);
        return;
      }

      setState(() => _status = "جاري قراءة الصورة...");
      await Future.delayed(const Duration(milliseconds: 50));

      final bytes = await file.readAsBytes();
      final original = img.decodeImage(bytes);
      if (original == null) {
        setState(() {
          _status = "خطأ: صيغة الصورة غير مدعومة";
          _busy = false;
        });
        return;
      }

      setState(() => _status = "جاري المعالجة...");
      await Future.delayed(const Duration(milliseconds: 50));

      // 1. تصغير الصورة لـ 640x640
      final resized = img.copyResize(original, width: 640, height: 640);
      
      // 2. قراءة البكسلات كبلوك واحد
      final rawBytes = resized.getBytes(order: img.ChannelOrder.rgb);

      // 3. الكتابة المباشرة في ذاكرة الموديل (بدون reshape)
      final inputTensor = _interpreter!.getInputTensor(0);
      final inputBuffer = inputTensor.data.buffer.asFloat32List();
      const planeSize = 640 * 640;

      // الترتيب NCHW (Channel, Height, Width)
      for (int i = 0; i < planeSize; i++) {
        inputBuffer[i] = rawBytes[i * 3] / 255.0;                // R
        inputBuffer[planeSize + i] = rawBytes[i * 3 + 1] / 255.0; // G
        inputBuffer[2 * planeSize + i] = rawBytes[i * 3 + 2] / 255.0; // B
      }

      // 4. التشغيل
      _interpreter!.invoke();

      // 5. قراءة النتائج من ذاكرة الموديل مباشرة
      final outputTensor = _interpreter!.getOutputTensor(0);
      final outputBuffer = outputTensor.data.buffer.asFloat32List();
      final outShape = outputTensor.shape;

      final numAnchors = outShape[2];
      final numChannels = outShape[1];
      const threshold = 0.25;
      final List<Detection> detections = [];
      double maxScore = 0.0;

      for (int i = 0; i < numAnchors; i++) {
        double bestScore = 0;
        int bestClass = -1;
        for (int c = 4; c < numChannels; c++) {
          final s = outputBuffer[c * numAnchors + i];
          if (s > bestScore) {
            bestScore = s;
            bestClass = c - 4;
          }
        }
        if (bestScore > maxScore) maxScore = bestScore;
        if (bestScore <= threshold) continue;

        double x = outputBuffer[0 * numAnchors + i];
        double y = outputBuffer[1 * numAnchors + i];
        double w = outputBuffer[2 * numAnchors + i];
        double h = outputBuffer[3 * numAnchors + i];

        if (x > 1.5 || y > 1.5 || w > 1.5 || h > 1.5) {
          x /= 640.0; y /= 640.0; w /= 640.0; h /= 640.0;
        }

        final left = (x - w / 2).clamp(0.0, 1.0);
        final top = (y - h / 2).clamp(0.0, 1.0);
        final right = (x + w / 2).clamp(0.0, 1.0);
        final bottom = (y + h / 2).clamp(0.0, 1.0);

        detections.add(Detection(
          Rect.fromLTRB(left, top, right, bottom),
          bestScore,
          bestClass,
        ));
      }

      // 6. NMS (فلترة المربعات المتداخلة)
      detections.sort((a, b) => b.score.compareTo(a.score));
      final kept = <Detection>[];
      for (final d in detections) {
        bool overlap = false;
        for (final k in kept) {
          if (_iou(d.box, k.box) > 0.45) {
            overlap = true;
            break;
          }
        }
        if (!overlap) kept.add(d);
      }

      // 7. رسم المربعات
      final drawImage = original.clone();
      for (final d in kept) {
        final x1 = (d.box.left * original.width).round().clamp(0, original.width - 1);
        final y1 = (d.box.top * original.height).round().clamp(0, original.height - 1);
        final x2 = (d.box.right * original.width).round().clamp(0, original.width - 1);
        final y2 = (d.box.bottom * original.height).round().clamp(0, original.height - 1);

        img.drawRect(
          drawImage,
          x1: x1, y1: y1, x2: x2, y2: y2,
          color: img.ColorRgb8(255, 0, 0),
          thickness: 4,
        );
      }

      setState(() {
        _resultImage = drawImage;
        _stats = "Detections: ${kept.length} | Max: ${maxScore.toStringAsFixed(2)}";
        _status = kept.isEmpty ? "خلصنا - الموديل ملقاش وحدات ⚠️" : "خلصنا ✅ (${kept.length} وحدة)";
        _busy = false;
      });

    } catch (e) {
      setState(() {
        _status = "خطأ: $e";
        _busy = false;
      });
    }
  }

  double _iou(Rect a, Rect b) {
    final intersect = a.intersect(b);
    if (intersect.width <= 0 || intersect.height <= 0) return 0.0;
    final interArea = intersect.width * intersect.height;
    final unionArea = a.width * a.height + b.width * b.height - interArea;
    if (unionArea <= 0) return 0.0;
    return interArea / unionArea;
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Clash Elixir V3')),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(12),
        child: Column(
          children: [
            Text(_status, textAlign: TextAlign.center, style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
            const SizedBox(height: 12),
            ElevatedButton.icon(
              onPressed: _interpreter == null || _busy ? null : _pickAndDetect,
              icon: const Icon(Icons.image),
              label: Text(_busy ? 'جاري المعالجة...' : 'اختر صورة'),
            ),
            const SizedBox(height: 12),
            if (_stats.isNotEmpty)
              Text(_stats, style: const TextStyle(fontSize: 15, color: Colors.green, fontWeight: FontWeight.bold)),
            const SizedBox(height: 12),
            if (_resultImage != null)
              Image.memory(Uint8List.fromList(img.encodeJpg(_resultImage!)), fit: BoxFit.contain),
          ],
        ),
      ),
    );
  }
}
