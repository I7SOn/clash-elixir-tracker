import 'dart:math';
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final cameras = await availableCameras();
  runApp(MyApp(cameras: cameras));
}

class MyApp extends StatelessWidget {
  final List<CameraDescription> cameras;
  const MyApp({super.key, required this.cameras});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      home: CameraScreen(cameras: cameras),
    );
  }
}

class CameraScreen extends StatefulWidget {
  final List<CameraDescription> cameras;
  const CameraScreen({super.key, required this.cameras});

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> {
  late CameraController _controller;
  Interpreter? _interpreter;
  bool _isDetecting = false;
  List<Rect> _boxes = [];

  @override
  void initState() {
    super.initState();
    _initCamera();
    _loadModel();
  }

  Future<void> _initCamera() async {
    _controller = CameraController(widget.cameras[0], ResolutionPreset.medium);
    await _controller.initialize();
    if (mounted) setState(() {});
    
    _controller.startImageStream((CameraImage image) {
      if (!_isDetecting && _interpreter != null) {
        _isDetecting = true;
        _runInference(image);
      }
    });
  }

  Future<void> _loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset('assets/models/best_int8.tflite');
      print('✅ Model loaded successfully');
    } catch (e) {
      print('❌ Failed to load model: $e');
    }
  }

  Future<void> _runInference(CameraImage image) async {
    try {
      // 1. تحويل الصورة
      img.Image? convertedImage;
      if (image.format.group == ImageFormatGroup.yuv420) {
        convertedImage = _convertYUV420ToImage(image);
      } else if (image.format.group == ImageFormatGroup.bgra8888) {
        convertedImage = _convertBGRA8888ToImage(image);
      }

      if (convertedImage == null) return;

      // 2. تصغير الصورة لـ 640x640 (حسب الموديل الجديد)
      var resizedImage = img.copyResize(convertedImage, width: 640, height: 640);
      
      // 3. تجهيز الانبوت
      var input = List.generate(1, (i) => List.generate(640, (j) => List.generate(640, (k) => 
        [resizedImage.getPixel(j, k).r.toInt(), resizedImage.getPixel(j, k).g.toInt(), resizedImage.getPixel(j, k).b.toInt()]
      )));

      // 4. تجهيز الاوتبوت ديناميكياً حسب الموديل
      var outputShape = _interpreter!.getOutputTensor(0).shape;
      var numChannels = outputShape[1];
      var numAnchors = outputShape[2];
      
      var output = List.generate(1, (i) => List.generate(numChannels, (j) => List.filled(numAnchors, 0.0)));

      // 5. التشغيل
      _interpreter!.run(input, output);

      // 6. معالجة النتيجة
      List<Rect> detectedBoxes = [];
      var outputData = output[0];
      
      for (int i = 0; i < numAnchors; i++) {
        double maxScore = 0;
        for (int c = 4; c < numChannels; c++) {
          double score = outputData[c][i];
          if (score > maxScore) {
            maxScore = score;
          }
        }

        if (maxScore > 0.5) { // نسبة الثقة
          double x = outputData[0][i];
          double y = outputData[1][i];
          double w = outputData[2][i];
          double h = outputData[3][i];
          
          // لو الإحداثيات بالبكسل نحولها لنسبة مئوية
          if (x > 1.0 || y > 1.0) {
             x /= 640.0; y /= 640.0; w /= 640.0; h /= 640.0;
          }
          
          detectedBoxes.add(Rect.fromLTWH(x - w/2, y - h/2, w, h));
        }
      }

      if (mounted) {
        setState(() {
          _boxes = detectedBoxes;
        });
      }

    } catch (e) {
      print('❌ Inference error: $e');
    } finally {
      _isDetecting = false;
    }
  }

  img.Image _convertYUV420ToImage(CameraImage cameraImage) {
    final width = cameraImage.width;
    final height = cameraImage.height;
    final uvRowStride = cameraImage.planes[1].bytesPerRow;
    final uvPixelStride = cameraImage.planes[1].bytesPerPixel ?? 1;
    final image = img.Image(width: width, height: height);
    final yPlane = cameraImage.planes[0].bytes;
    final uPlane = cameraImage.planes[1].bytes;
    final vPlane = cameraImage.planes[2].bytes;

    for (var h = 0; h < height; h++) {
      for (var w = 0; w < width; w++) {
        final uvIndex = h * uvRowStride + w * uvPixelStride;
        final yIndex = h * cameraImage.planes[0].bytesPerRow + w;
        final y = yPlane[yIndex];
        final u = uPlane[uvIndex];
        final v = vPlane[uvIndex];
        final r = (y + 1.402 * (v - 128)).clamp(0, 255).toInt();
        final g = (y - 0.344136 * (u - 128) - 0.714136 * (v - 128)).clamp(0, 255).toInt();
        final b = (y + 1.772 * (u - 128)).clamp(0, 255).toInt();
        image.setPixelRgb(w, h, r, g, b);
      }
    }
    return image;
  }

  img.Image _convertBGRA8888ToImage(CameraImage cameraImage) {
    return img.Image.fromBytes(
      width: cameraImage.width,
      height: cameraImage.height,
      bytes: cameraImage.planes[0].bytes.buffer,
      order: img.ChannelOrder.bgra,
    );
  }

  @override
  void dispose() {
    _controller.dispose();
    _interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!_controller.value.isInitialized) {
      return const Scaffold(body: Center(child: CircularProgressIndicator()));
    }
    
    return Scaffold(
      body: Stack(
        children: [
          SizedBox.expand(
            child: FittedBox(
              fit: BoxFit.cover,
              child: SizedBox(
                width: _controller.value.previewSize!.height,
                height: _controller.value.previewSize!.width,
                child: CameraPreview(_controller),
              ),
            ),
          ),
          Positioned.fill(
            child: CustomPaint(
              painter: BoxPainter(_boxes),
            ),
          ),
          Positioned(
            bottom: 50,
            left: 20,
            child: Container(
              color: Colors.black54,
              padding: const EdgeInsets.all(10),
              child: Text(
                'Elixir Tracker V2 (Boxes: ${_boxes.length})',
                style: const TextStyle(color: Colors.white, fontSize: 20),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class BoxPainter extends CustomPainter {
  final List<Rect> boxes;
  BoxPainter(this.boxes);

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = Colors.red
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3.0;

    for (var box in boxes) {
      final rect = Rect.fromLTRB(
        box.left * size.width,
        box.top * size.height,
        box.right * size.width,
        box.bottom * size.height,
      );
      canvas.drawRect(rect, paint);
    }
  }

  @override
  bool shouldRepaint(CustomPainter oldDelegate) => true;
}
