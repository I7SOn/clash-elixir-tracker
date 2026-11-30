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
      var inType = _interpreter!.getInputTensor(0).type;
      var outType = _interpreter!.getOutputTensor(0).type;
      if (mounted) {
        setState(() {
          _debugInfo = "In: $inputShape ($inType)\nOut: $outputShape ($outType)";
        });
      }
    } catch (e) {
      if (mounted) setState(() { _debugInfo = "Load Error: $e"; });
    }
  }

  Future<void> _runInference(CameraImage image) async {
    try {
      img.Image? convertedImage;
      if (image.format.group == ImageFormatGroup.yuv420) {
        convertedImage = _convertYUV420ToImage(image);
      } else if (image.format.group == ImageFormatGroup.bgra8888) {
        convertedImage = _convertBGRA8888ToImage(image);
      }

      if (convertedImage == null) {
        _isDetecting = false;
        return;
      }

      var resizedImage = img.copyResize(convertedImage, width: 640, height: 640);
      
      // تجهيز الانبوت [1, 3, 640, 640] مع التطبيع (Normalization)
      var input = List.generate(
        1,
        (b) => List.generate(
          3,
          (c) => List.generate(
            640,
            (h) => List.filled(640, 0.0),
          ),
        ),
      );

      for (int y = 0; y < 640; y++) {
        for (int x = 0; x < 640; x++) {
          var pixel = resizedImage.getPixel(x, y);
          // السر هنا: القسمة على 255
          input[0][0][y][x] = pixel.r / 255.0;
          input[0][1][y][x] = pixel.g / 255.0;
          input[0][2][y][x] = pixel.b / 255.0;
        }
      }

      var outputShape = _interpreter!.getOutputTensor(0).shape;
      var output = List.generate(
        outputShape[0], 
        (i) => List.generate(
          outputShape[1], 
          (j) => List.filled(outputShape[2], 0.0)
        )
      );

      _interpreter!.run(input, output);

      List<Rect> detectedBoxes = [];
      double currentMax = 0.0;
      
      int numAnchors = outputShape[2];
      for (int i = 0; i < numAnchors; i++) {
         double maxScore = 0;
         for (int c = 4; c < outputShape[1]; c++) {
             if (output[0][c][i] > maxScore) maxScore = output[0][c][i];
         }
         
         if (maxScore > currentMax) currentMax = maxScore;

         // لو لسه في مشكلة ممكن ننزل دي لـ 0.05
         if (maxScore > 0.10) {
             double x = output[0][0][i];
             double y = output[0][1][i];
             double w = output[0][2][i];
             double h = output[0][3][i];
             
             if (x > 1.0 || y > 1.0) { x /= 640.0; y /= 640.0; w /= 640.0; h /= 640.0; }
             
             detectedBoxes.add(Rect.fromLTWH(x - w/2, y - h/2, w, h));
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
                  Text(_debugInfo, style: const TextStyle(color: Colors.white, fontSize: 12)),
                ],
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
