import os
import shutil
import subprocess
import zipfile
from typing import Generator, List, Optional

import cv2
import requests


class Fun:
    """通用工具类：文件操作、视频转码、网络请求。"""

    def __init__(self):
        pass

    def get_ffmpeg_executable(self) -> Optional[str]:
        """按优先级查找可用的 ffmpeg 可执行文件。"""
        env_ffmpeg = os.getenv('FFMPEG_PATH')
        if env_ffmpeg and os.path.exists(env_ffmpeg):
            return env_ffmpeg

        system_ffmpeg = shutil.which('ffmpeg')
        if system_ffmpeg:
            return system_ffmpeg

        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        bundled_ffmpeg = os.path.join(
            project_root,
            'ffmpeg-7.1-full_build',
            'ffmpeg-7.1-full_build',
            'bin',
            'ffmpeg.exe',
        )
        if os.path.exists(bundled_ffmpeg):
            return bundled_ffmpeg

        external_ffmpeg = (
            r'D:\bridge_detection_web\bridge_detection_web'
            r'\ffmpeg-7.1-full_build\ffmpeg-7.1-full_build\bin\ffmpeg.exe'
        )
        if os.path.exists(external_ffmpeg):
            return external_ffmpeg

        return None

    def save_data(self, data: str, url: str) -> None:
        """将 JSON 数据上传到服务端接口。"""
        headers = {'Content-Type': 'application/json'}
        try:
            response = requests.post(url, data=data, headers=headers, timeout=10)
            response.raise_for_status()
            print('记录上传成功')
        except requests.RequestException as e:
            print(f'记录上传失败: {e}')

    def convert_avi_to_mp4(
        self,
        input_path: str,
        output_path: str = './runs/video/output.mp4',
    ) -> Generator[float, None, None]:
        """使用 FFmpeg 将 AVI 转成 MP4，并按百分比返回进度。"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        ffmpeg_executable = self.get_ffmpeg_executable()
        if not ffmpeg_executable:
            raise RuntimeError('FFmpeg 不可用，请安装 ffmpeg 或配置 FFMPEG_PATH。')

        ffmpeg_command = [ffmpeg_executable, '-i', input_path, '-vcodec', 'libx264', output_path, '-y']
        try:
            process = subprocess.Popen(ffmpeg_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except Exception as e:
            raise RuntimeError(f'启动 ffmpeg 失败: {e}') from e

        total_duration = self.get_video_duration(input_path)

        for line in process.stderr:
            if 'time=' in line:
                try:
                    time_str = line.split('time=')[1].split(' ')[0]
                    h, m, s = map(float, time_str.split(':'))
                    processed_time = h * 3600 + m * 60 + s
                    if total_duration > 0:
                        yield min((processed_time / total_duration) * 100, 100)
                except (ValueError, IndexError) as e:
                    print(f'解析 FFmpeg 进度失败: {e}')
                    yield 0

        process.wait()
        if process.returncode == 0:
            yield 100
            return

        raise RuntimeError(f'FFmpeg 转码失败，返回码: {process.returncode}')

    def get_video_duration(self, path: str) -> float:
        """获取视频时长（秒）。"""
        try:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                print(f'无法打开视频文件: {path}')
                return 0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            return total_frames / fps if fps > 0 else 0
        except Exception as e:
            print(f'获取视频时长失败: {e}')
            return 0

    def get_file_names(self, directory: str) -> List[str]:
        """获取目录中的文件名列表。"""
        try:
            return [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
        except (FileNotFoundError, PermissionError) as e:
            print(f'读取目录失败: {e}')
            return []

    def upload(self, file_path: str, upload_url: str = 'http://localhost:9999/files/upload') -> Optional[dict]:
        """上传单个文件，成功返回服务端 data 字段。"""
        print(file_path)
        try:
            with open(file_path, 'rb') as file:
                files = {'file': (os.path.basename(file_path), file)}
                response = requests.post(upload_url, files=files, timeout=30)
                response.raise_for_status()
                print('文件上传成功')
                return response.json().get('data')
        except (FileNotFoundError, requests.RequestException) as e:
            print(f'文件上传失败: {e}')
            return None

    def download(self, url: str, save_path: str) -> bool:
        """下载文件到本地路径。"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        try:
            with requests.get(url, stream=True, timeout=10) as response:
                response.raise_for_status()
                with open(save_path, 'wb') as file:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            file.write(chunk)
            print(f'文件下载成功: {save_path}')
            return True
        except requests.RequestException as e:
            print(f'下载失败: {e}')
            return False

    def cleanup_files(self, file_paths: List[str]) -> None:
        """删除指定文件列表。"""
        for path in file_paths:
            try:
                if os.path.exists(path):
                    os.remove(path)
                    print(f'已删除文件: {path}')
            except OSError as e:
                print(f'删除文件失败 {path}: {e}')

    def cleanup_resources(self, cap: cv2.VideoCapture, video_writer: Optional[cv2.VideoWriter]) -> None:
        """释放 OpenCV 资源。"""
        try:
            if cap and cap.isOpened():
                cap.release()
            if video_writer is not None:
                video_writer.release()
            cv2.destroyAllWindows()
            print('资源已释放')
        except Exception as e:
            print(f'释放资源失败: {e}')

    def download_folder(self, url: str, dest_folder: str) -> None:
        """下载 zip 文件并解压，扁平化到目标目录。"""
        try:
            if not os.path.exists(dest_folder):
                os.makedirs(dest_folder)

            response = requests.get(url, stream=True)
            response.raise_for_status()

            filename = url.split('/')[-1] or 'downloaded_file.zip'
            temp_path = os.path.join(dest_folder, filename)

            with open(temp_path, 'wb') as file:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        file.write(chunk)

            temp_extract_path = os.path.join(dest_folder, 'temp_extract')
            if os.path.exists(temp_extract_path):
                shutil.rmtree(temp_extract_path)
            os.makedirs(temp_extract_path)

            if zipfile.is_zipfile(temp_path):
                with zipfile.ZipFile(temp_path, 'r') as zip_ref:
                    zip_ref.extractall(temp_extract_path)
            else:
                raise ValueError('下载文件不是有效的 zip 压缩包')

            for root, _, files in os.walk(temp_extract_path):
                for file in files:
                    src_path = os.path.join(root, file)
                    dest_path = os.path.join(dest_folder, file)

                    base, ext = os.path.splitext(file)
                    counter = 1
                    while os.path.exists(dest_path):
                        new_filename = f'{base}_{counter}{ext}'
                        dest_path = os.path.join(dest_folder, new_filename)
                        counter += 1

                    shutil.move(src_path, dest_path)

            shutil.rmtree(temp_extract_path)
            os.remove(temp_path)
            print(f'文件下载并解压成功: {dest_folder}')

        except requests.exceptions.RequestException as e:
            print(f'下载失败: {e}')
        except zipfile.BadZipFile as e:
            print(f'解压失败: {e}')
        except Exception as e:
            print(f'处理下载文件时发生错误: {e}')

    def process_list(self, input_list):
        """去重并按业务规则移除“正常”标签。"""
        unique_list = []
        seen = set()
        for item in input_list:
            if item not in seen:
                seen.add(item)
                unique_list.append(item)

        if '正常' in unique_list and len(unique_list) > 1:
            unique_list = [item for item in unique_list if item != '正常']

        return unique_list


if __name__ == '__main__':
    fun = Fun()
    files = fun.get_file_names('./')
    print('当前目录文件:', files)
