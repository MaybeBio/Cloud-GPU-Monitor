import unittest

from cloudgpu.fields import extra_fields
from cloudgpu.models import GpuOffer


def offer(**kwargs):
    base = dict(
        platform="gpushare",
        service_kind="machine",
        gpu_model="NVIDIA GeForce RTX 4060 Ti",
        display_name="NVIDIA GeForce RTX 4060 Ti",
        description="MACH123",
        gpu_memory_gb=16,
        free=3,
        total=8,
        region="西北",
        machine_id="MACH123",
        price_per_hour=0.8,
        charge_type="payg",
        url="https://example.com",
        checked_at="2026-12-12T15:53:16Z",
    )
    base.update(kwargs)
    return GpuOffer(**base)


class ExtraFieldTests(unittest.TestCase):
    def test_gpushare_units_and_labels(self):
        item = offer(
            extra={
                "gpu_used": 5,
                "gpu_toolkit_version": "12.8",
                "vm_type": "docker",
                "memory_total_gb": 256.0,
                "ram_per_gpu_gb": 32.0,
                "cpu_cores": 64,
                "cpu_per_gpu": 8.0,
                "rent_deadline": "2027-12-21T02:37:00Z",
                "physical_cpu_num": 64,
                "disk_gb": 7168.0,
                "disk_type": "NVME",
                "driver_version": "570.211.01",
                "os_name": "ubuntu 22.04",
                "net_upload_mbps": 838.9,
                "net_download_mbps": 838.9,
                "min_cuda_version": "11.0",
                "status": 1,
                "is_online": True,
                "system": "docker",
                "payg_status": 1,
                "payg_enable": 1,
                "sku_price": 0.8,
                "skus": [{"skuName": "payg"}],
                "raw": {"token": "secret"},
            }
        )
        fields = dict(extra_fields(item))
        self.assertEqual(fields["已用 GPU"], "5 张")
        self.assertEqual(fields["CUDA Toolkit"], "12.8")
        self.assertEqual(fields["容器类型"], "Docker")
        self.assertEqual(fields["总内存"], "256 GB")
        self.assertEqual(fields["每卡内存"], "32 GB")
        self.assertEqual(fields["CPU 核数"], "64 核")
        self.assertEqual(fields["每卡 CPU"], "8 核")
        self.assertEqual(fields["物理 CPU 核数"], "64 核")
        self.assertEqual(fields["磁盘容量"], "7168 GB")
        self.assertEqual(fields["上行带宽"], "838.9 Mbps")
        self.assertEqual(fields["机器状态"], "正常")
        self.assertEqual(fields["在线状态"], "在线")
        self.assertEqual(fields["按量状态"], "可用")
        self.assertEqual(fields["按量可用"], "是")
        self.assertNotIn("系统类型", fields)
        self.assertNotIn("sku_price", fields)
        self.assertNotIn("skus", fields)
        self.assertNotIn("raw", fields)
        self.assertNotIn("secret", " ".join(fields.values()))

    def test_autodl_codes_and_nested_base_info(self):
        item = offer(
            platform="autodl",
            machine_id="m1",
            extra={
                "on_line": 1,
                "enable_container_pro": False,
                "machine_base_info": {
                    "docker_version": "24.0",
                    "kernel_version": "5.15",
                    "machine_feature": "GPU",
                    "container_mem_cache_optimized": True,
                },
                "disk_expand_price": {
                    "daily_price": 1.5,
                    "weekly_price": 9.0,
                    "monthly_price": 30.0,
                },
            },
        )
        fields = dict(extra_fields(item))
        self.assertEqual(fields["在线状态"], "在线")
        self.assertEqual(fields["容器 Pro"], "否")
        self.assertEqual(fields["Docker 版本"], "24.0")
        self.assertEqual(fields["内核版本"], "5.15")
        self.assertEqual(fields["缓存优化"], "是")
        self.assertEqual(
            fields["扩容存储价格"],
            "日 ¥1.50 / 周 ¥9.00 / 月 ¥30.00",
        )

    def test_gpugeek_cloud_units(self):
        item = offer(
            platform="gpugeek",
            extra={
                "memory_gb": 128,
                "memory_bytes": 137438953472,
                "vram_gb": 24,
                "instance_discount": 0.8,
                "original_price": 3.0,
                "discounted_price": 2.4,
                "cpu_core_num": 16,
                "label_name": "A区",
            },
        )
        fields = dict(extra_fields(item))
        self.assertEqual(fields["内存"], "128 GB")
        self.assertEqual(fields["CPU 核数"], "16 核")
        self.assertEqual(fields["实例折扣"], "80%")
        self.assertEqual(fields["原价"], "¥3.00/时")
        self.assertEqual(fields["折后价"], "¥2.40/时")
        self.assertNotIn("内存字节", fields)
        self.assertNotIn("显存", fields)
        self.assertNotIn("规格 ID", fields)

    def test_gongji_units(self):
        item = offer(
            platform="gongji",
            extra={
                "gpu_count": 8,
                "cpu_cores": 96,
                "memory_gb": 768,
                "memory_mb": 786432,
                "ram_per_gpu_gb": 96.0,
                "region_code": "beijing",
            },
        )
        fields = dict(extra_fields(item))
        self.assertEqual(fields["整机 GPU"], "8 张")
        self.assertEqual(fields["CPU 核数"], "96 核")
        self.assertEqual(fields["内存"], "768 GB")
        self.assertEqual(fields["每卡内存"], "96 GB")
        self.assertNotIn("总内存", fields)

    def test_matpool_memory_units(self):
        item = offer(
            platform="matpool",
            extra={
                "ram_mb": 65536,
                "ram_per_gpu_gb": 32.0,
                "total_ram_mb": 262144,
                "disk_gb": 2048,
                "instance_discount": 0.8,
                "original_price": 3.0,
                "discounted_price": 2.4,
            },
        )
        fields = dict(extra_fields(item))
        self.assertEqual(fields["每卡内存"], "32 GB")
        self.assertEqual(fields["总内存"], "256 GB")
        self.assertEqual(fields["磁盘容量"], "2048 GB")
        self.assertEqual(fields["实例折扣"], "80%")
        self.assertEqual(fields["原价"], "¥3.00/时")
        self.assertEqual(fields["折后价"], "¥2.40/时")


if __name__ == "__main__":
    unittest.main()
