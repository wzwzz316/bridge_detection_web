import ast
import json
import os
import shutil

import cv2
from flask import Flask, Response, request
from flask_socketio import SocketIO, emit
from ultralytics import YOLO

from utils import chatApi, predictBatch, predictImg
from utils.Fun import Fun


class VideoProcessingApp:
    def __init__(self, host='127.0.0.1', port=5000):
        self.app = Flask(__name__)
        self.socketio = SocketIO(self.app, cors_allowed_origins='*')
        self.host = host
        self.port = port
        self.fun = Fun()
        self.setup_routes()

        # API Key 建议改为环境变量，这里先保持与原项目一致
        self.DeepSeek = 'sk-97bfc7b7627247b6857f824bf49d3d0d'
        self.Qwen = 'sk-mobdyiooxgltueumnriwvnfyvwimhibdxuzxgxuqgzghtjhe'

        self.data = {}
        self.paths = {
            'download': './runs/video/download.mp4',
            'output': './runs/video/output.mp4',
            'camera_output': './runs/video/camera_output.avi',
            'video_output': './runs/video/video_output.avi',
        }
        self.recording = False

    @staticmethod
    def _to_float(value, default=0.5):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def clear_folder(self, folder_path):
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            return

        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)

    def setup_routes(self):
        self.app.add_url_rule('/file_names', 'file_names', self.file_names, methods=['GET'])
        self.app.add_url_rule('/predictImgBatch', 'predictImgBatch', self.predictImgBatch, methods=['POST'])
        self.app.add_url_rule('/predictImg', 'predictImg', self.predictImg, methods=['POST'])
        self.app.add_url_rule('/predictVideo', 'predictVideo', self.predictVideo)
        self.app.add_url_rule('/predictCamera', 'predictCamera', self.predictCamera)
        self.app.add_url_rule('/stopCamera', 'stopCamera', self.stopCamera, methods=['GET'])

        @self.socketio.on('connect')
        def handle_connect():
            print('WebSocket connected!')
            emit('message', {'data': '已连接到 WebSocket 服务器'})

        @self.socketio.on('disconnect')
        def handle_disconnect():
            print('WebSocket disconnected!')

    def run(self):
        self.socketio.run(self.app, host=self.host, port=self.port, allow_unsafe_werkzeug=True)

    def predictImgBatch(self):
        data = request.get_json()
        self.data.clear()
        self.data.update({
            'imgFolderUrl': data['imgFolderUrl'],
            'username': data['username'],
            'weight': data['weight'],
            'conf': data['conf'],
        })

        # 每次开始前清空批量输入与输出目录
        self.clear_folder('./runs/imgBatch')
        self.clear_folder('./runs/resultBatch')

        self.fun.download_folder(self.data['imgFolderUrl'], './runs/imgBatch')

        predictor = predictBatch.ImagePredictor(
            weights_path='./weights/' + self.data['weight'],
            input_folder='./runs/imgBatch',
            output_folder='./runs/resultBatch',
            conf=self._to_float(self.data['conf']),
            data=self.data,
        )

        batch_result = predictor.predict_batch()

        # 保持与旧接口兼容：若字段是字符串列表格式则转回列表
        for item in batch_result:
            if isinstance(item.get('label'), str):
                try:
                    item['label'] = ast.literal_eval(item['label'])
                except Exception:
                    item['label'] = [item['label']]
            if isinstance(item.get('confidence'), str):
                try:
                    item['confidence'] = ast.literal_eval(item['confidence'])
                except Exception:
                    item['confidence'] = [item['confidence']]
            if item.get('status') == 'failed':
                item['label'] = ['预测失败']
                item['confidence'] = ['0.00%']

        # 关键修改：不再在本次请求结束后删除目录，保留到下一次开始前再清理
        return {
            'code': 0,
            'message': '预测成功',
            'data': batch_result,
        }

    def file_names(self):
        weight_items = [{'value': name, 'label': name} for name in self.fun.get_file_names('./weights')]
        return json.dumps({'weight_items': weight_items}, ensure_ascii=False)

    def predictImg(self):
        data = request.get_json()
        self.data.clear()
        self.data.update({
            'username': data['username'],
            'weight': data['weight'],
            'conf': data['conf'],
            'startTime': data['startTime'],
            'inputImg': data['inputImg'],
            'ai': data['ai'],
        })

        predictor = predictImg.ImagePredictor(
            weights_path='./weights/{}'.format(self.data['weight']),
            img_path=self.data['inputImg'],
            save_path='./runs/result.jpg',
            conf=self._to_float(self.data['conf']),
        )

        results = predictor.predict()
        uploaded_url = self.fun.upload('./runs/result.jpg')

        if results['labels'] != '预测失败':
            self.data['status'] = 200
            self.data['message'] = '预测成功'
            self.data['outImg'] = uploaded_url
            self.data['allTime'] = results['allTime']
            self.data['confidence'] = json.dumps(results['confidences'], ensure_ascii=False)
            self.data['label'] = json.dumps(results['labels'], ensure_ascii=False)
        else:
            self.data['status'] = 400
            self.data['message'] = '该图片无法识别，请重新上传！'

        if self.data['ai'] == 'DeepSeek' and self.data['status'] == 200:
            self.socketio.emit('message', {'data': '检测完成，正在生成 DeepSeek AI 建议'})
            chat = chatApi.ChatAPI(deepseek_api_key=self.DeepSeek, qwen_api_key=self.Qwen)
            labels = self.fun.process_list(results['labels'])
            label_text = '、'.join(labels) if labels else '无明显目标'
            prompt = "我使用YOLO对桥梁损坏进行了检测分类，接下来我会告诉你检测到了哪些缺陷或位置，请你帮我生成一些实质性的建议，包括这些缺陷对桥梁使用可能造成的风险，以及桥梁维护或修复建议，只需回答我要的结果。这是我检测到的结果：" + label_text + '请给出风险评估、应急处置建议和管理防护建议。'
            messages = [{'role': 'user', 'content': prompt}]
            self.data['suggestion'] = chat.deepseek_request([{'role': 'system', 'content': 'You are a helpful assistant'}] + messages)
        elif self.data['ai'] == 'Qwen' and self.data['status'] == 200:
            self.socketio.emit('message', {'data': '检测完成，正在生成 Qwen AI 建议'})
            chat = chatApi.ChatAPI(deepseek_api_key=self.DeepSeek, qwen_api_key=self.Qwen)
            labels = self.fun.process_list(results['labels'])
            label_text = '、'.join(labels) if labels else '无明显目标'
            prompt = "我使用YOLO对桥梁损坏进行了检测分类，接下来我会告诉你检测到了哪些缺陷或位置，请你帮我生成一些实质性的建议，包括这些缺陷对桥梁使用可能造成的风险，以及桥梁维护或修复建议，只需回答我要的结果。这是我检测到的结果：" + label_text + '请给出风险评估、应急处置建议和管理防护建议。'
            messages = [{'role': 'user', 'content': prompt}]
            self.data['suggestion'] = chat.qwen_request(messages)
        else:
            self.data['suggestion'] = '未选择AI，无AI建议'

        return json.dumps(self.data, ensure_ascii=False)

    def predictVideo(self):
        self.data.clear()
        self.data.update({
            'username': request.args.get('username'),
            'weight': request.args.get('weight'),
            'conf': request.args.get('conf'),
            'startTime': request.args.get('startTime'),
            'inputVideo': request.args.get('inputVideo'),
        })

        self.fun.cleanup_files([
            self.paths['download'],
            self.paths['output'],
            self.paths['video_output'],
        ])

        if not self.fun.download(self.data['inputVideo'], self.paths['download']):
            raise ValueError('视频下载失败')

        cap = cv2.VideoCapture(self.paths['download'])
        if not cap.isOpened():
            raise ValueError('无法打开视频文件')

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = 20

        video_writer = cv2.VideoWriter(
            self.paths['video_output'],
            cv2.VideoWriter_fourcc(*'XVID'),
            fps,
            (640, 480),
        )
        model = YOLO('./weights/{}'.format(self.data['weight']))

        def generate():
            try:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame = cv2.resize(frame, (640, 480))
                    results = model.predict(source=frame, conf=self._to_float(self.data['conf']), show=False)
                    processed_frame = results[0].plot()
                    video_writer.write(processed_frame)
                    _, jpeg = cv2.imencode('.jpg', processed_frame)
                    yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n'
            finally:
                self.fun.cleanup_resources(cap, video_writer)
                self.socketio.emit('message', {'data': '处理完成，正在保存！'})
                try:
                    for progress in self.fun.convert_avi_to_mp4(self.paths['video_output'], self.paths['output']):
                        self.socketio.emit('progress', {'data': progress})
                    uploaded_url = self.fun.upload(self.paths['output'])
                    self.data['outVideo'] = uploaded_url
                    self.fun.save_data(json.dumps(self.data, ensure_ascii=False), 'http://localhost:9999/videoRecords')
                except Exception as e:
                    self.socketio.emit('message', {'data': '保存失败: {}'.format(e)})

        return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

    def predictCamera(self):
        self.data.clear()
        self.data.update({
            'username': request.args.get('username'),
            'weight': request.args.get('weight'),
            'conf': request.args.get('conf'),
            'startTime': request.args.get('startTime'),
        })

        self.fun.cleanup_files([
            self.paths['output'],
            self.paths['camera_output'],
        ])
        self.socketio.emit('message', {'data': '正在加载，请稍等'})

        model = YOLO('./weights/{}'.format(self.data['weight']))
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        video_writer = cv2.VideoWriter(
            self.paths['camera_output'],
            cv2.VideoWriter_fourcc(*'XVID'),
            20,
            (640, 480),
        )
        self.recording = True

        def generate():
            try:
                while self.recording:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    results = model.predict(source=frame, imgsz=640, conf=self._to_float(self.data['conf']), show=False)
                    processed_frame = results[0].plot()

                    if self.recording and video_writer:
                        video_writer.write(processed_frame)

                    _, jpeg = cv2.imencode('.jpg', processed_frame)
                    yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n'
            finally:
                self.fun.cleanup_resources(cap, video_writer)
                self.socketio.emit('message', {'data': '处理完成，正在保存！'})
                try:
                    for progress in self.fun.convert_avi_to_mp4(self.paths['camera_output'], self.paths['output']):
                        self.socketio.emit('progress', {'data': progress})
                    uploaded_url = self.fun.upload(self.paths['output'])
                    self.data['outVideo'] = uploaded_url
                    self.fun.save_data(json.dumps(self.data, ensure_ascii=False), 'http://localhost:9999/cameraRecords')
                except Exception as e:
                    self.socketio.emit('message', {'data': '保存失败: {}'.format(e)})

        return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

    def stopCamera(self):
        self.recording = False
        return json.dumps({'status': 200, 'message': '预测成功', 'code': 0}, ensure_ascii=False)


if __name__ == '__main__':
    video_app = VideoProcessingApp()
    video_app.run()
