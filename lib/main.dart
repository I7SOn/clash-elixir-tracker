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
  String _debugInfo = "Loading...";
  double _maxConfidence = 0.0;
  
  img.Image? _previewImage; // عشان نعرض اللي الموديل شايفه
  int _frameCount = 0;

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
      var inputShape = _interpreter!.getInputTensor(0).shape;
      var outputShape = _interpreter!.getOutputTensor(0).shape;
      if (mounted) {
        setState(() {
          _debugInfo = "In: $inputShape\nOut: $outputShape";
        });
      }
    } catch (e) {
      if (mounted) setState(() { _debugInfo = "Load Error: $e"; });
    }
  }

  Future<void> _runInference(CameraImage image) async {
    try {
      // 1. تحويل الصورة
      img.Image? convertedImage = _convertCameraImage(image);
      if (convertedImage == null) {
        _isDetecting = false;
        return;
      }

      // 2. لف الصورة عشان تبقى طولية (عشان تطابق اتجاه اللعبة)
      int sensorOrientation = widget.cameras[0].sensorOrientation;
      if (sensorOrientation == 90) {
        convertedImage = img.copyRotate(convertedImage, angle: 90);
      } else if (sensorOrientation == 270) {
        convertedImage = img.copyRotate(convertedImage, angle: 270);
      }

      // 3. تصغير الصورة لـ 640x640
      var resizedImage = img.copyResize(convertedImage, width: 640, height: 640);

      // تحديث الصورة الصغيرة اللي بتظهر على الشاشة كل 10 فريمات (عشان الشاشة متعلقش)
      _frameCount++;
      if (_frameCount % 10 == 0 && mounted) {
        setState(() {
          _previewImage = img.copyResize(resizedImage, width: 100, height: 100);
        });
      }

      // 4. الكتابة في ذاكرة الموديل
      var inputTensor = _interpreter!.getInputTensor(0);
      var inputBuffer = inputTensor.data.buffer.asFloat32List();
      var bytes = resizedImage.getBytes(order: img.ChannelOrder.rgb);

      for (int i = 0; i < 640 * 640; i++) {
        inputBuffer[i] = bytes[i * 3] / 255.0; // R
        inputBuffer[640 * 640 + i] = bytes[i * 3 + 1] / 255.0; // G
        inputBuffer[2 * 640 * 640 + i] = bytes[i * 3 + 2] / 255.0; // B
      }

      // 5. التشغيل
      _interpreter!.invoke();

      // 6. قراءة النتائج
      var outputTensor = _interpreter!.getOutputTensor(0);
      var outputShape = outputTensor.shape;
      var outputBuffer = outputTensor.data.buffer.asFloat32List();
      
      List<Rect> detectedBoxes = [];
      double currentMax = 0.0;
      int numAnchors = outputShape[2];
      int numChannels = outputShape[1];

      for (int i = 0; i < numAnchors; i++) {
        double maxScore = 0;
        for (int c = 4; c < numChannels; c++) {
          double score = outputBuffer[c * numAnchors + i];
          if (score > maxScore) maxScore = score;
        }

        if (maxScore > currentMax) currentMax = maxScore;

        if (maxScore > 0.15) {
          double x = outputBuffer[0 * numAnchors + i];
          double y = outputBuffer[1 * numAnchors + i];
          double w = outputBuffer[2 * numAnchors + i];
          double h = outputBuffer[3 * numAnchors + i];

          if (x > 1.0 || y > 1.0) {
            x /= 640.0;
            y /= 640.0;
            w /= 640.0;
            h /= 640.0;
          }

          detectedBoxes.add(Rect.fromLTWH(x - w / 2, y - h / 2, w, h));
        }
      }

      if (mounted) {
        setState(() {
          _boxes = detectedBoxes;
          _maxConfidence = currentMax;
        });
      }

    } catch (e) {
      print('Inference error: $e');
    } finally {
      _isDetecting = false;
    }
  }

  img.Image? _convertCameraImage(CameraImage image) {
    try {
      if (image.format.group == ImageFormatGroup.bgra8888) {
        return img.Image.fromBytes(
          width: image.width,
          height: image.height,
          bytes: image.planes[0].bytes.buffer,
          order: img.ChannelOrder.bgra,
        );
      } else if (image.format.group == ImageFormatGroup.yuv420) {
        final width = image.width;
        final height = image.height;
        final yPlane = image.planes[0];
        final outImage = img.Image(width: width, height: height);

        if (image.planes.length == 3) {
          final uPlane = image.planes[1];
          final vPlane = image.planes[2];
          final yRowStride = yPlane.bytesPerRow;
          final uvRowStride = uPlane.bytesPerRow;
          final uvPixelStride = uPlane.bytesPerPixel ?? 1;

          for (var h = 0; h < height; h++) {
            for (var w = 0; w < width; w++) {
              final uvIndex = (h ~/ 2) * uvRowStride + (w ~/ 2) * uvPixelStride;
              final yIndex = h * yRowStride + w;
              final y = yPlane.bytes[yIndex];
              final u = uPlane.bytes[uvIndex] - 128;
              final v = vPlane.bytes[uvIndex] - 128;

              final r = (y + 1.402 * v).clamp(0, 255).toInt();
              final g = (y - 0.344136 * u - 0.714136 * v).clamp(0, 255).toInt();
              final b = (y + 1.772 * u).clamp(0, 255).toInt();
              outImage.setPixelRgb(w, h, r, g, b);
            }
          }
        } else if (image.planes.length == 2) {
          final uvPlane = image.planes[1];
          final yRowStride = yPlane.bytesPerRow;
          final uvRowStride = uvPlane.bytesPerRow;

          for (var h = 0; h < height; h++) {
            for (var w = 0; w < width; w++) {
              final yIndex = h * yRowStride + w;
              final uvIndex = (h ~/ 2) * uvRowStride + (w ~/ 2) * 2;
              final y = yPlane.bytes[yIndex];
              final v = uvPlane.bytes[uvIndex] - 128;
              final u = uvPlane.bytes[uvIndex + 1] - 128;

              final r = (y + 1.402 * v).clamp(0, 255).toInt();
              final g = (y - 0.344136 * u - 0.714136 * v).clamp(0, 255).toInt();
              final b = (y + 1.772 * u).clamp(0, 255).toInt();
              outImage.setPixelRgb(w, h, r, g, b);
            }
          }
        }
        return outImage;
      }
    } catch (e) {
      print("Convert error: $e");
    }
    return null;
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
            top: 50,
            left: 10,
            child: Container(
              color: Colors.black54,
              padding: const EdgeInsets.all(8),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('Boxes: ${_boxes.length}', style: const TextStyle(color: Colors.green, fontSize: 18, fontWeight: FontWeight.bold)),
                  Text('Max Conf: ${_maxConfidence.toStringAsFixed(2)}', style: const TextStyle(color: Colors.yellow, fontSize: 16)),
                  Text(_debugInfo, style: const TextStyle(color: Colors.white, fontSize: 10)),
                ],
              ),
            ),
          ),
          // المربع الصغير اللي بيورينا الموديل شايف إيه
          if (_previewImage != null)
            Positioned(
              top: 150,
              left: 10,
              child: Container(
                width: 100,
                height: 100,
                decoration: BoxDecoration(border: Border.all(color: Colors.green, width: 2)),
                child: Image.memory(
                  Uint8List.fromList(img.encodeJpg(_previewImage!)),
                  fit: BoxFit.cover,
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
