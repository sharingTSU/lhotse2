"""
音频特征提取并行化对比测试脚本

目标：
1. 利用 CPU 多核加速音频特征提取（Fbank/MFCC）
2. 对比测试：单机多进程 vs Dask 分布式运行
3. 正确性验证：两种方法提取的特征数值完全一致
4. 记录对比测试的耗时，给出加速比
5. 注意：避免内存爆炸；注意文件句柄限制，并发数优先验证4和8

环境要求：
- Python 3.9+
- 4 核以上 CPU
- 16GB+ 内存
- 依赖：lhotse, torch, torchaudio, numpy, dask, distributed (可选)
"""

import argparse
import gc
import multiprocessing
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

warnings.filterwarnings("ignore")

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

try:
    from distributed import Client, LocalCluster
    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False
    Client = None
    LocalCluster = None

from lhotse import (
    CutSet,
    Fbank,
    FbankConfig,
    LilcomChunkyWriter,
    LilcomFilesWriter,
    Mfcc,
    MfccConfig,
    MonoCut,
    Recording,
    RecordingSet,
    SupervisionSegment,
    load_manifest,
)
from lhotse.audio import AudioSource


@dataclass
class TestResult:
    """测试结果数据类"""
    method: str
    feature_type: str
    num_jobs: int
    num_files: int
    total_duration: float
    elapsed_time: float
    memory_peak_mb: float
    memory_pressure_peak: float
    open_files_peak: int
    features_hash: str
    speedup: Optional[float] = None
    is_correct: Optional[bool] = None


def get_memory_usage() -> float:
    """获取当前内存使用量（MB）"""
    if PSUTIL_AVAILABLE:
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    return 0.0


def get_open_file_handles() -> int:
    """获取当前打开的文件句柄数量"""
    if PSUTIL_AVAILABLE:
        process = psutil.Process(os.getpid())
        try:
            return process.num_fds()
        except Exception:
            return -1
    return -1


def get_memory_pressure() -> float:
    """获取系统内存压力（0.0-1.0，越高表示压力越大）"""
    if PSUTIL_AVAILABLE:
        try:
            mem = psutil.virtual_memory()
            return mem.percent / 100.0
        except Exception:
            return 0.0
    return 0.0


def check_system_health() -> Dict[str, Any]:
    """检查系统健康状态"""
    health = {
        "memory_usage_mb": get_memory_usage(),
        "memory_pressure": get_memory_pressure(),
        "open_file_handles": get_open_file_handles(),
        "timestamp": time.time()
    }
    return health


def cleanup_resources():
    """强制清理资源"""
    # 强制垃圾回收
    gc.collect()
    
    # 清理 PyTorch 缓存（如果可用）
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    
    # 关闭 lhotse 缓存的文件句柄
    try:
        from lhotse.features.io import close_cached_file_handles
        close_cached_file_handles()
    except Exception:
        pass


def create_test_audio_files(
    output_dir: str,
    num_files: int = 10,
    duration: float = 5.0,
    sampling_rate: int = 16000,
    formats: List[str] = ["wav"]
) -> List[Tuple[str, str]]:
    """
    创建测试音频文件（使用随机噪声）
    
    Args:
        output_dir: 输出目录
        num_files: 文件数量
        duration: 每个文件的时长（秒）
        sampling_rate: 采样率
        formats: 音频格式列表，支持 "wav" 和 "mp3"
    
    Returns:
        列表，每个元素为 (文件路径, 格式)
    """
    import torchaudio
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    audio_files = []
    
    for i in range(num_files):
        # 生成随机噪声
        num_samples = int(duration * sampling_rate)
        audio = torch.randn(1, num_samples) * 0.1
        
        # 选择格式
        fmt = formats[i % len(formats)]
        filename = f"test_audio_{i:04d}.{fmt}"
        filepath = output_path / filename
        
        # 保存音频
        if fmt == "wav":
            torchaudio.save(str(filepath), audio, sampling_rate, format="wav")
        elif fmt == "mp3":
            torchaudio.save(str(filepath), audio, sampling_rate, format="mp3", compression=128)
        
        audio_files.append((str(filepath), fmt))
        print(f"Created {filepath}")
    
    return audio_files


def create_cuts_from_audio_files(audio_files: List[Tuple[str, str]]) -> CutSet:
    """
    从音频文件创建 CutSet
    
    Args:
        audio_files: 音频文件列表，每个元素为 (文件路径, 格式)
    
    Returns:
        CutSet 对象
    """
    recordings = []
    supervisions = []
    
    for i, (filepath, fmt) in enumerate(audio_files):
        # 创建 Recording
        recording = Recording.from_file(filepath)
        recordings.append(recording)
        
        # 创建 SupervisionSegment
        supervision = SupervisionSegment(
            id=f"sup_{i:04d}",
            recording_id=recording.id,
            start=0.0,
            duration=recording.duration,
            channel=0,
            text=f"test text {i}"
        )
        supervisions.append(supervision)
    
    # 创建 RecordingSet
    recording_set = RecordingSet.from_recordings(recordings)
    
    # 创建 CutSet
    cuts = CutSet.from_manifests(
        recordings=recording_set,
        supervisions=SupervisionSegment.from_items(supervisions)
    )
    
    return cuts


def extract_features_multiprocess(
    cuts: CutSet,
    feature_type: str = "fbank",
    num_jobs: int = 4,
    storage_type: str = "lilcom_chunky",
    output_dir: Optional[str] = None
) -> Tuple[CutSet, float, str, float, float, int]:
    """
    使用单机多进程提取特征
    
    Args:
        cuts: CutSet 对象
        feature_type: 特征类型，"fbank" 或 "mfcc"
        num_jobs: 并行进程数
        storage_type: 存储类型，"lilcom_chunky" 或 "lilcom_files"
        output_dir: 输出目录（如果为 None，则使用临时目录）
    
    Returns:
        元组: (处理后的 CutSet, 耗时秒数, 特征哈希, 内存峰值MB, 内存压力峰值, 打开文件句柄峰值)
    """
    # 创建特征提取器
    if feature_type.lower() == "fbank":
        extractor = Fbank(FbankConfig(sampling_rate=16000, num_mel_bins=80))
    elif feature_type.lower() == "mfcc":
        extractor = Mfcc(MfccConfig(sampling_rate=16000, num_ceps=13))
    else:
        raise ValueError(f"Unsupported feature type: {feature_type}")
    
    # 选择存储类型
    if storage_type == "lilcom_chunky":
        storage_writer = LilcomChunkyWriter
    elif storage_type == "lilcom_files":
        storage_writer = LilcomFilesWriter
    else:
        raise ValueError(f"Unsupported storage type: {storage_type}")
    
    # 使用临时目录或指定目录
    temp_dir = None
    if output_dir is None:
        temp_dir = TemporaryDirectory()
        storage_path = temp_dir.name
    else:
        storage_path = output_dir
    
    # 初始化监控指标
    peak_memory = 0.0
    peak_memory_pressure = 0.0
    peak_open_files = 0
    
    try:
        # 记录开始时间和内存
        start_time = time.time()
        start_memory = get_memory_usage()
        
        # 记录初始系统状态
        initial_health = check_system_health()
        peak_memory_pressure = initial_health["memory_pressure"]
        peak_open_files = initial_health["open_file_handles"]
        
        # 创建多进程执行器
        with ProcessPoolExecutor(
            max_workers=num_jobs,
            mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            # 提取特征
            cuts_with_feats = cuts.compute_and_store_features(
                extractor=extractor,
                storage_path=storage_path,
                num_jobs=num_jobs,
                executor=executor,
                storage_type=storage_writer,
                progress_bar=True
            )
            
            # 执行后检查系统状态
            post_health = check_system_health()
            current_memory = get_memory_usage() - start_memory
            
            if current_memory > peak_memory:
                peak_memory = current_memory
            if post_health["memory_pressure"] > peak_memory_pressure:
                peak_memory_pressure = post_health["memory_pressure"]
            if post_health["open_file_handles"] > peak_open_files:
                peak_open_files = post_health["open_file_handles"]
        
        # 计算耗时
        elapsed_time = time.time() - start_time
        
        # 计算特征哈希（用于验证正确性）
        features_hash = compute_features_hash(cuts_with_feats)
        
        # 最终资源清理
        cleanup_resources()
        
        return cuts_with_feats, elapsed_time, features_hash, peak_memory, peak_memory_pressure, peak_open_files
    
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()
        
        # 强制垃圾回收
        cleanup_resources()


def extract_features_dask(
    cuts: CutSet,
    feature_type: str = "fbank",
    num_jobs: int = 4,
    storage_type: str = "lilcom_chunky",
    output_dir: Optional[str] = None
) -> Tuple[CutSet, float, str, float, float, int]:
    """
    使用 Dask 分布式提取特征
    
    Args:
        cuts: CutSet 对象
        feature_type: 特征类型，"fbank" 或 "mfcc"
        num_jobs: 并行任务数
        storage_type: 存储类型，"lilcom_chunky" 或 "lilcom_files"
        output_dir: 输出目录（如果为 None，则使用临时目录）
    
    Returns:
        元组: (处理后的 CutSet, 耗时秒数, 特征哈希, 内存峰值MB, 内存压力峰值, 打开文件句柄峰值)
    """
    if not DASK_AVAILABLE:
        raise ImportError("Dask is not installed. Please install it with: pip install dask distributed")
    
    # 创建特征提取器
    if feature_type.lower() == "fbank":
        extractor = Fbank(FbankConfig(sampling_rate=16000, num_mel_bins=80))
    elif feature_type.lower() == "mfcc":
        extractor = Mfcc(MfccConfig(sampling_rate=16000, num_ceps=13))
    else:
        raise ValueError(f"Unsupported feature type: {feature_type}")
    
    # 选择存储类型
    if storage_type == "lilcom_chunky":
        storage_writer = LilcomChunkyWriter
    elif storage_type == "lilcom_files":
        storage_writer = LilcomFilesWriter
    else:
        raise ValueError(f"Unsupported storage type: {storage_type}")
    
    # 使用临时目录或指定目录
    temp_dir = None
    if output_dir is None:
        temp_dir = TemporaryDirectory()
        storage_path = temp_dir.name
    else:
        storage_path = output_dir
    
    # 初始化监控指标
    peak_memory = 0.0
    peak_memory_pressure = 0.0
    peak_open_files = 0
    
    try:
        # 记录开始时间和内存
        start_time = time.time()
        start_memory = get_memory_usage()
        
        # 记录初始系统状态
        initial_health = check_system_health()
        peak_memory_pressure = initial_health["memory_pressure"]
        peak_open_files = initial_health["open_file_handles"]
        
        # 创建 Dask 本地集群
        cluster = LocalCluster(
            n_workers=num_jobs,
            threads_per_worker=1,
            processes=True,
            memory_limit="4GB"  # 限制每个 worker 的内存
        )
        
        client = Client(cluster)
        print(f"Dask cluster started: {client.scheduler_info()['address']}")
        print(f"Number of workers: {len(client.scheduler_info()['workers'])}")
        
        try:
            # 提取特征
            cuts_with_feats = cuts.compute_and_store_features(
                extractor=extractor,
                storage_path=storage_path,
                num_jobs=num_jobs,
                executor=client,
                storage_type=storage_writer,
                progress_bar=True
            )
            
            # 执行后检查系统状态
            post_health = check_system_health()
            current_memory = get_memory_usage() - start_memory
            
            if current_memory > peak_memory:
                peak_memory = current_memory
            if post_health["memory_pressure"] > peak_memory_pressure:
                peak_memory_pressure = post_health["memory_pressure"]
            if post_health["open_file_handles"] > peak_open_files:
                peak_open_files = post_health["open_file_handles"]
            
            # 计算耗时
            elapsed_time = time.time() - start_time
            
            # 计算特征哈希（用于验证正确性）
            features_hash = compute_features_hash(cuts_with_feats)
            
            # 最终资源清理
            cleanup_resources()
            
            return cuts_with_feats, elapsed_time, features_hash, peak_memory, peak_memory_pressure, peak_open_files
        
        finally:
            # 关闭 Dask 客户端和集群
            client.close()
            cluster.close()
            cleanup_resources()
    
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()
        
        # 强制垃圾回收
        cleanup_resources()


def compute_features_hash(cuts: CutSet) -> str:
    """
    计算 CutSet 中所有特征的哈希值，用于验证正确性
    
    Args:
        cuts: 带有特征的 CutSet
    
    Returns:
        哈希字符串
    """
    import hashlib
    
    all_features = []
    
    for cut in cuts:
        if cut.has_features:
            # 加载特征
            feats = cut.load_features()
            # 转换为字节并添加到列表
            all_features.append(feats.tobytes())
    
    # 合并所有特征字节并计算哈希
    combined = b"".join(all_features)
    hash_obj = hashlib.md5(combined)
    
    return hash_obj.hexdigest()


def verify_features_correctness(
    cuts1: CutSet,
    cuts2: CutSet,
    tolerance: float = 1e-6
) -> Tuple[bool, Dict[str, float]]:
    """
    验证两个 CutSet 中的特征是否数值一致
    
    Args:
        cuts1: 第一个 CutSet
        cuts2: 第二个 CutSet
        tolerance: 数值容差
    
    Returns:
        元组: (是否一致, 统计信息字典)
    """
    stats = {
        "max_diff": 0.0,
        "mean_diff": 0.0,
        "num_cuts": 0,
        "matching_cuts": 0
    }
    
    all_diffs = []
    
    # 按 ID 排序以确保顺序一致
    cuts1_dict = {cut.id: cut for cut in cuts1}
    cuts2_dict = {cut.id: cut for cut in cuts2}
    
    for cut_id in cuts1_dict:
        if cut_id not in cuts2_dict:
            continue
        
        cut1 = cuts1_dict[cut_id]
        cut2 = cuts2_dict[cut_id]
        
        if not cut1.has_features or not cut2.has_features:
            continue
        
        stats["num_cuts"] += 1
        
        # 加载特征
        feats1 = cut1.load_features()
        feats2 = cut2.load_features()
        
        # 检查形状
        if feats1.shape != feats2.shape:
            print(f"Warning: Feature shape mismatch for cut {cut_id}: {feats1.shape} vs {feats2.shape}")
            continue
        
        # 计算差异
        diff = np.abs(feats1 - feats2)
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)
        
        all_diffs.append(diff)
        
        if max_diff > stats["max_diff"]:
            stats["max_diff"] = max_diff
        
        if max_diff <= tolerance:
            stats["matching_cuts"] += 1
    
    # 计算统计信息
    if all_diffs:
        combined_diffs = np.concatenate([d.flatten() for d in all_diffs])
        stats["mean_diff"] = np.mean(combined_diffs)
        stats["std_diff"] = np.std(combined_diffs)
    
    # 检查是否所有特征都一致
    is_correct = stats["matching_cuts"] == stats["num_cuts"] and stats["max_diff"] <= tolerance
    
    return is_correct, stats


def run_single_comparison(
    cuts: CutSet,
    feature_type: str,
    num_jobs: int,
    baseline_time: Optional[float] = None
) -> Tuple[TestResult, TestResult]:
    """
    运行单组对比测试（多进程 vs Dask）
    
    Args:
        cuts: CutSet 对象
        feature_type: 特征类型
        num_jobs: 并行任务数
        baseline_time: 基线时间（用于计算加速比）
    
    Returns:
        元组: (多进程测试结果, Dask 测试结果)
    """
    print(f"\n{'='*60}")
    print(f"Testing {feature_type.upper()} with {num_jobs} jobs")
    print(f"{'='*60}")
    
    # 计算总时长
    total_duration = sum(cut.duration for cut in cuts)
    num_files = len(cuts)
    
    # 运行多进程测试
    print(f"\n--- Multiprocess Test ---")
    cleanup_resources()
    
    try:
        cuts_mp, time_mp, hash_mp, memory_mp, mem_pressure_mp, open_files_mp = extract_features_multiprocess(
            cuts=cuts,
            feature_type=feature_type,
            num_jobs=num_jobs
        )
    except Exception as e:
        print(f"Multiprocess test failed: {e}")
        raise
    
    result_mp = TestResult(
        method="multiprocess",
        feature_type=feature_type,
        num_jobs=num_jobs,
        num_files=num_files,
        total_duration=total_duration,
        elapsed_time=time_mp,
        memory_peak_mb=memory_mp,
        memory_pressure_peak=mem_pressure_mp,
        open_files_peak=open_files_mp,
        features_hash=hash_mp,
        speedup=baseline_time / time_mp if baseline_time else 1.0
    )
    
    print(f"Multiprocess time: {time_mp:.2f}s")
    print(f"Multiprocess memory peak: {memory_mp:.2f}MB")
    print(f"Multiprocess memory pressure: {mem_pressure_mp:.1%}")
    print(f"Multiprocess open files peak: {open_files_mp}")
    print(f"Multiprocess features hash: {hash_mp}")
    
    # 运行 Dask 测试（如果可用）
    result_dask = None
    if DASK_AVAILABLE:
        print(f"\n--- Dask Test ---")
        cleanup_resources()
        
        try:
            cuts_dask, time_dask, hash_dask, memory_dask, mem_pressure_dask, open_files_dask = extract_features_dask(
                cuts=cuts,
                feature_type=feature_type,
                num_jobs=num_jobs
            )
        except Exception as e:
            print(f"Dask test failed: {e}")
            memory_dask = 0.0
            mem_pressure_dask = 0.0
            open_files_dask = 0
            time_dask = float('inf')
            hash_dask = ""
        
        result_dask = TestResult(
            method="dask",
            feature_type=feature_type,
            num_jobs=num_jobs,
            num_files=num_files,
            total_duration=total_duration,
            elapsed_time=time_dask,
            memory_peak_mb=memory_dask,
            memory_pressure_peak=mem_pressure_dask,
            open_files_peak=open_files_dask,
            features_hash=hash_dask,
            speedup=baseline_time / time_dask if baseline_time and time_dask != float('inf') else None
        )
        
        print(f"Dask time: {time_dask:.2f}s" if time_dask != float('inf') else "Dask time: Failed")
        print(f"Dask memory peak: {memory_dask:.2f}MB")
        print(f"Dask memory pressure: {mem_pressure_dask:.1%}")
        print(f"Dask open files peak: {open_files_dask}")
        print(f"Dask features hash: {hash_dask}")
        
        # 验证正确性
        if hash_mp and hash_dask:
            is_correct, stats = verify_features_correctness(cuts_mp, cuts_dask)
            result_mp.is_correct = is_correct
            result_dask.is_correct = is_correct
            
            print(f"\n--- Correctness Verification ---")
            print(f"Features match: {is_correct}")
            print(f"Max difference: {stats.get('max_diff', 0):.2e}")
            print(f"Mean difference: {stats.get('mean_diff', 0):.2e}")
    
    return result_mp, result_dask


def print_results_summary(results: List[TestResult]):
    """
    打印测试结果汇总
    
    Args:
        results: 测试结果列表
    """
    print(f"\n{'='*100}")
    print(f"{'TEST RESULTS SUMMARY':^100}")
    print(f"{'='*100}")
    
    # 按特征类型分组
    results_by_feature = {}
    for result in results:
        if result.feature_type not in results_by_feature:
            results_by_feature[result.feature_type] = []
        results_by_feature[result.feature_type].append(result)
    
    for feature_type, feature_results in results_by_feature.items():
        print(f"\n--- {feature_type.upper()} Features ---")
        print(f"{'Method':<15} {'Jobs':<6} {'Time(s)':<12} {'Speedup':<10} {'Mem(MB)':<10} {'MemPress':<10} {'OpenFiles':<10} {'Correct':<8} {'Hash':<10}")
        print(f"{'-'*15} {'-'*6} {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*10}")
        
        # 找到单进程的时间作为基线
        baseline_result = next((r for r in feature_results if r.method == "multiprocess" and r.num_jobs == 1), None)
        baseline_time = baseline_result.elapsed_time if baseline_result else None
        
        for result in feature_results:
            speedup_str = f"{result.speedup:.2f}x" if result.speedup else "N/A"
            correct_str = "Yes" if result.is_correct else "No" if result.is_correct is not None else "N/A"
            hash_short = result.features_hash[:8] if result.features_hash else "N/A"
            mem_press_str = f"{result.memory_pressure_peak:.1%}" if result.memory_pressure_peak > 0 else "N/A"
            open_files_str = str(result.open_files_peak) if result.open_files_peak > 0 else "N/A"
            
            print(f"{result.method:<15} {result.num_jobs:<6} {result.elapsed_time:<12.2f} {speedup_str:<10} {result.memory_peak_mb:<10.2f} {mem_press_str:<10} {open_files_str:<10} {correct_str:<8} {hash_short:<10}")
        
        # 打印加速比分析
        print(f"\nSpeedup Analysis (relative to 1 job):")
        mp_results = [r for r in feature_results if r.method == "multiprocess"]
        dask_results = [r for r in feature_results if r.method == "dask"]
        
        if mp_results:
            print(f"\n  Multiprocess:")
            for r in sorted(mp_results, key=lambda x: x.num_jobs):
                if baseline_time:
                    speedup = baseline_time / r.elapsed_time
                    efficiency = speedup / r.num_jobs * 100
                    print(f"    {r.num_jobs} jobs: {speedup:.2f}x speedup, {efficiency:.1f}% efficiency")
        
        if dask_results:
            print(f"\n  Dask:")
            for r in sorted(dask_results, key=lambda x: x.num_jobs):
                if baseline_time and r.elapsed_time != float('inf'):
                    speedup = baseline_time / r.elapsed_time
                    efficiency = speedup / r.num_jobs * 100
                    print(f"    {r.num_jobs} jobs: {speedup:.2f}x speedup, {efficiency:.1f}% efficiency")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="Audio Feature Extraction Parallelization Comparison Test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default settings (10 files, 5s each, test 4 and 8 jobs)
  python test_feature_extraction_parallel.py
  
  # Run with custom settings
  python test_feature_extraction_parallel.py --num-files 20 --duration 10 --jobs 2 4 8
  
  # Test only Fbank features
  python test_feature_extraction_parallel.py --features fbank
  
  # Use existing audio files
  python test_feature_extraction_parallel.py --audio-dir ./my_audio_files
        """
    )
    
    parser.add_argument(
        "--audio-dir",
        type=str,
        default=None,
        help="Directory containing existing audio files (wav/mp3). If not provided, test files will be generated."
    )
    parser.add_argument(
        "--num-files",
        type=int,
        default=10,
        help="Number of test audio files to generate (default: 10)"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Duration of each test audio file in seconds (default: 5.0)"
    )
    parser.add_argument(
        "--sampling-rate",
        type=int,
        default=16000,
        help="Sampling rate for test audio files (default: 16000)"
    )
    parser.add_argument(
        "--formats",
        type=str,
        nargs="+",
        default=["wav"],
        choices=["wav", "mp3"],
        help="Audio formats to test (default: ['wav'])"
    )
    parser.add_argument(
        "--features",
        type=str,
        nargs="+",
        default=["fbank", "mfcc"],
        choices=["fbank", "mfcc"],
        help="Feature types to test (default: ['fbank', 'mfcc'])"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        nargs="+",
        default=[1, 4, 8],
        help="Number of parallel jobs to test (default: [1, 4, 8])"
    )
    parser.add_argument(
        "--storage-type",
        type=str,
        default="lilcom_chunky",
        choices=["lilcom_chunky", "lilcom_files"],
        help="Feature storage type (default: lilcom_chunky)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for test results. If not provided, results are printed to console."
    )
    parser.add_argument(
        "--skip-dask",
        action="store_true",
        help="Skip Dask tests even if Dask is available"
    )
    
    args = parser.parse_args()
    
    # 打印配置信息
    print(f"\n{'='*80}")
    print(f"{'AUDIO FEATURE EXTRACTION PARALLELIZATION COMPARISON TEST':^80}")
    print(f"{'='*80}")
    print(f"\nConfiguration:")
    print(f"  Audio directory: {args.audio_dir or 'Generated'}")
    print(f"  Number of files: {args.num_files}")
    print(f"  Duration per file: {args.duration}s")
    print(f"  Sampling rate: {args.sampling_rate}Hz")
    print(f"  Audio formats: {args.formats}")
    print(f"  Feature types: {args.features}")
    print(f"  Parallel jobs: {args.jobs}")
    print(f"  Storage type: {args.storage_type}")
    print(f"  Skip Dask: {args.skip_dask}")
    
    # 检查 Dask 可用性
    global DASK_AVAILABLE
    if args.skip_dask:
        DASK_AVAILABLE = False
        print(f"\nDask tests skipped as requested.")
    elif not DASK_AVAILABLE:
        print(f"\nDask not available. Install with: pip install dask distributed")
    else:
        print(f"\nDask is available. Will run Dask comparison tests.")
    
    # 创建临时目录用于测试
    with TemporaryDirectory() as temp_dir:
        # 准备音频文件
        print(f"\n{'='*80}")
        print(f"{'PREPARING TEST DATA':^80}")
        print(f"{'='*80}")
        
        if args.audio_dir:
            # 使用现有音频文件
            audio_path = Path(args.audio_dir)
            if not audio_path.exists():
                raise ValueError(f"Audio directory not found: {args.audio_dir}")
            
            # 查找所有 wav 和 mp3 文件
            audio_files = []
            for fmt in args.formats:
                for filepath in audio_path.glob(f"*.{fmt}"):
                    audio_files.append((str(filepath), fmt))
            
            if not audio_files:
                raise ValueError(f"No audio files found in {args.audio_dir} with formats: {args.formats}")
            
            print(f"Found {len(audio_files)} audio files in {args.audio_dir}")
        else:
            # 生成测试音频文件
            audio_dir = Path(temp_dir) / "audio"
            audio_files = create_test_audio_files(
                output_dir=str(audio_dir),
                num_files=args.num_files,
                duration=args.duration,
                sampling_rate=args.sampling_rate,
                formats=args.formats
            )
        
        # 创建 CutSet
        print(f"\nCreating CutSet from audio files...")
        cuts = create_cuts_from_audio_files(audio_files)
        print(f"Created CutSet with {len(cuts)} cuts")
        print(f"Total audio duration: {sum(c.duration for c in cuts):.2f}s")
        
        # 运行测试
        print(f"\n{'='*80}")
        print(f"{'RUNNING COMPARISON TESTS':^80}")
        print(f"{'='*80}")
        
        all_results = []
        
        # 对每个特征类型运行测试
        for feature_type in args.features:
            # 首先运行单进程测试作为基线
            print(f"\n{'='*60}")
            print(f"Running baseline test (1 job) for {feature_type.upper()}")
            print(f"{'='*60}")
            
            baseline_mp, baseline_dask = run_single_comparison(
                cuts=cuts,
                feature_type=feature_type,
                num_jobs=1
            )
            
            all_results.append(baseline_mp)
            if baseline_dask:
                all_results.append(baseline_dask)
            
            baseline_time = baseline_mp.elapsed_time
            
            # 对其他并发数运行测试
            for num_jobs in args.jobs:
                if num_jobs == 1:
                    continue  # 已经运行过了
                
                result_mp, result_dask = run_single_comparison(
                    cuts=cuts,
                    feature_type=feature_type,
                    num_jobs=num_jobs,
                    baseline_time=baseline_time
                )
                
                all_results.append(result_mp)
                if result_dask:
                    all_results.append(result_dask)
        
        # 打印结果汇总
        print_results_summary(all_results)
        
        # 保存结果到文件（如果指定了输出目录）
        if args.output_dir:
            output_path = Path(args.output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # 保存为 CSV
            import csv
            
            csv_path = output_path / "test_results.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Method", "FeatureType", "NumJobs", "NumFiles", "TotalDuration",
                    "ElapsedTime", "MemoryPeakMB", "MemoryPressurePeak", "OpenFilesPeak",
                    "FeaturesHash", "Speedup", "IsCorrect"
                ])
                
                for result in all_results:
                    writer.writerow([
                        result.method,
                        result.feature_type,
                        result.num_jobs,
                        result.num_files,
                        result.total_duration,
                        result.elapsed_time,
                        result.memory_peak_mb,
                        result.memory_pressure_peak,
                        result.open_files_peak,
                        result.features_hash,
                        result.speedup if result.speedup else "",
                        result.is_correct if result.is_correct is not None else ""
                    ])
            
            print(f"\nResults saved to: {csv_path}")
            
            # 保存为 Markdown 报告
            md_path = output_path / "test_report.md"
            with open(md_path, "w") as f:
                f.write("# Audio Feature Extraction Parallelization Test Report\n\n")
                f.write("## Configuration\n\n")
                f.write(f"- Audio directory: {args.audio_dir or 'Generated'}\n")
                f.write(f"- Number of files: {args.num_files}\n")
                f.write(f"- Duration per file: {args.duration}s\n")
                f.write(f"- Sampling rate: {args.sampling_rate}Hz\n")
                f.write(f"- Audio formats: {args.formats}\n")
                f.write(f"- Feature types: {args.features}\n")
                f.write(f"- Parallel jobs: {args.jobs}\n")
                f.write(f"- Storage type: {args.storage_type}\n\n")
                
                f.write("## Results Summary\n\n")
                
                # 按特征类型分组
                results_by_feature = {}
                for result in all_results:
                    if result.feature_type not in results_by_feature:
                        results_by_feature[result.feature_type] = []
                    results_by_feature[result.feature_type].append(result)
                
                for feature_type, feature_results in results_by_feature.items():
                    f.write(f"### {feature_type.upper()} Features\n\n")
                    f.write("| Method | Jobs | Time (s) | Speedup | Memory (MB) | Mem Pressure | Open Files | Correct | Hash |\n")
                    f.write("|--------|------|----------|---------|-------------|--------------|------------|---------|------|\n")
                    
                    for result in feature_results:
                        speedup_str = f"{result.speedup:.2f}x" if result.speedup else "N/A"
                        correct_str = "Yes" if result.is_correct else "No" if result.is_correct is not None else "N/A"
                        hash_short = result.features_hash[:8] if result.features_hash else "N/A"
                        mem_press_str = f"{result.memory_pressure_peak:.1%}" if result.memory_pressure_peak > 0 else "N/A"
                        open_files_str = str(result.open_files_peak) if result.open_files_peak > 0 else "N/A"
                        
                        f.write(f"| {result.method} | {result.num_jobs} | {result.elapsed_time:.2f} | {speedup_str} | {result.memory_peak_mb:.2f} | {mem_press_str} | {open_files_str} | {correct_str} | {hash_short} |\n")
                    
                    f.write("\n")
            
            print(f"Report saved to: {md_path}")
    
    print(f"\n{'='*80}")
    print(f"{'TEST COMPLETED':^80}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()