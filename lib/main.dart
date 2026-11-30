import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return const MaterialApp(
      debugShowCheckedModeBanner: false,
      home: HomeScreen(),
    );
  }
}

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  Interpreter? _interpreter;
  img.Image? _resultImage;
  String _status = "جاري تحميل الموديل...";
  String _boxes = "";
  double _maxConf = 0.0;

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
      setState(() => _status = "خطأ: $e");
    }
  }

  Future<void> _pickAndDetect() async {
    final picker = ImagePicker();
    final XFile? file = await picker.pickImage(source: ImageSource.gallery);
    if (file == null) return;

    setState(() => _status = "جاري المعالجة...");

    final bytes = await file.readAsBytes();
    final original = img.decodeImage(bytes);
    if (original == null) return;

    final resized = img.copyResize(original, width: 640, height: 640);

    var input = List<double>.filled(1 * 3 * 640 * 640, 0.0);
    int idx = 0;
    for (int c = 0; c < 3; c++) {
      for (int y = 0; y < 640; y++) {
        for (int x = 0; x < 640; x++) {
          final p = resized.getPixel(x, y);
          if (c == 0) input[idx++] = p.r / 255.0;
          if (c == 1) input[idx++] = p.g / 255.0;
          if (c == 2) input[idx++] = p.b / 255.0;
        }
      }
    }
    final inputBuf = input.reshape([1, 3, 640, 640]);

    var outShape = _interpreter!.getOutputTensor(0).shape;
    var output = List<double>.filled(
      1 * outShape[1] * outShape[2], 0.0
    ).reshape([1, outShape[1], outShape[2]]);

    _interpreter!.run(inputBuf, output);

    final drawImage = original.clone();
    int count = 0;
    double maxScore = 0.0;
    final numAnchors = outShape[2];
    final numChannels = outShape[1];
    final scaleX = original.width / 640.0;
    final scaleY = original.height / 640.0;

    for (int i = 0; i < numAnchors; i++) {
      double best = 0;
      for (int c = 4; c < numChannels; c++) {
        if (output[0][c][i] > best) best = output[0][c][i];
      }
      if (best > maxScore) maxScore = best;

      if (best > 0.25) {
        double x = output[0][0][i];
        double y = output[0][1][i];
        double w = output[0][2][i];
        double h = output[0][3][i];
        if (x > 1.0) { x /= 640; y /= 640; w /= 640; h /= 640; }

        int x1 = ((x - w / 2) * 640 * scaleX).round();
        int y1 = ((y - h / 2) * 640 * scaleY).round();
        int x2 = ((x + w / 2) * 640 * scaleX).round();
        int y2 = ((y + h / 2) * 640 * scaleY).round();

        img.drawRect(drawImage,
            x1: x1, y1: y1, x2: x2, y2: y2,
            color: img.ColorRgb8(255, 0, 0), thickness: 4);
        count++;
      }
    }

    setState(() {
      _resultImage = drawImage;
      _boxes = "عدد المربعات: $count";
      _maxConf = maxScore;
      _status = "خلصنا ✅";
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Elixir Tracker V3')),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(12),
        child: Column(
          children: [
            Text(_status, textAlign: TextAlign.center, style: const TextStyle(fontSize: 16)),
            const SizedBox(height: 10),
            ElevatedButton.icon(
              onPressed: _interpreter == null ? null : _pickAndDetect,
              icon: const Icon(Icons.image),
              label: const Text('اختر صورة'),
            ),
            const SizedBox(height: 10),
            if (_boxes.isNotEmpty)
              Text("$_boxes | Max Conf: ${_maxConf.toStringAsFixed(2)}",
                  style: const TextStyle(fontSize: 16, color: Colors.green, fontWeight: FontWeight.bold)),
            const SizedBox(height: 10),
            if (_resultImage != null)
              Image.memory(
                Uint8List.fromList(img.encodeJpg(_resultImage!)),
                fit: BoxFit.contain,
              ),
          ],
        ),
      ),
    );
  }
}
