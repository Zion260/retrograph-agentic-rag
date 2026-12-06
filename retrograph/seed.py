"""Deterministic, date-relative demo data for the shop."""

from __future__ import annotations

import json
from datetime import timedelta

from .database import get_connection, init_db, iso, now_local


def _ago(now, **kwargs):
    return now - timedelta(**kwargs)


def seed_if_empty(force: bool = False) -> bool:
    init_db()
    with get_connection() as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM products").fetchone()["n"]
        if count and not force:
            return False
        if force:
            for table in (
                "feedback",
                "tickets",
                "messages",
                "sessions",
                "logistics_events",
                "order_items",
                "orders",
                "products",
                "customers",
            ):
                conn.execute(f"DELETE FROM {table}")
        _seed(conn)
    return True


def _seed(conn) -> None:
    now = now_local()

    customers = [
        (
            "u_1001",
            "林小满",
            "138****6621",
            "黄金会员",
            2680,
            iso(_ago(now, days=420)),
        ),
        (
            "u_1002",
            "周予安",
            "139****2038",
            "普通会员",
            120,
            iso(_ago(now, days=90)),
        ),
    ]
    conn.executemany(
        "INSERT INTO customers (id,name,phone,member_level,points,joined_at) VALUES (?,?,?,?,?,?)",
        customers,
    )

    products = [
        (
            "AUD-AP2-BLK",
            "澄音 Air Pro 2 主动降噪耳机",
            "耳机音频",
            "澄音",
            899.0,
            1099.0,
            128,
            "🎧",
            json.dumps(
                [
                    "48dB 自适应主动降噪",
                    "单次 9 小时 / 充电盒 36 小时续航",
                    "双设备无缝切换，支持 LDAC",
                    "IPX5 防水，通勤运动都适合",
                ],
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "颜色": "曜石黑 / 云雾白",
                    "蓝牙": "5.4",
                    "单耳重量": "4.8g",
                    "充电接口": "USB-C / 无线充电",
                    "保修": "12 个月",
                },
                ensure_ascii=False,
            ),
            "旗舰级降噪耳机，适合通勤、差旅和长时间办公佩戴。",
            12,
        ),
        (
            "LAP-14P-16G",
            "凌越 14 Pro 轻薄本",
            "电脑办公",
            "凌越",
            5499.0,
            5999.0,
            23,
            "💻",
            json.dumps(
                [
                    "1.19kg 全金属机身",
                    "2.8K 120Hz 低蓝光屏",
                    "酷睿 Ultra 7 + 32GB 内存",
                    "70Wh 大电池，续航约 12 小时",
                ],
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "屏幕": "14 英寸 2.8K 120Hz",
                    "内存": "32GB LPDDR5x",
                    "硬盘": "1TB PCIe 4.0",
                    "接口": "2×雷电 4 / HDMI 2.1 / 3.5mm",
                    "重量": "1.19kg",
                },
                ensure_ascii=False,
            ),
            "面向移动办公和内容创作的轻旗舰笔记本。",
            24,
        ),
        (
            "WAT-S3-GRY",
            "脉动 Watch S3 智能手表",
            "智能穿戴",
            "脉动",
            1299.0,
            1499.0,
            64,
            "⌚",
            json.dumps(
                [
                    "1.43 英寸 AMOLED 常亮屏",
                    "全天心率、血氧与睡眠监测",
                    "典型续航 14 天",
                    "5ATM 防水，支持 100+ 运动模式",
                ],
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "表盘": "1.43 英寸 AMOLED",
                    "续航": "典型 14 天 / 重度 8 天",
                    "防水": "5ATM",
                    "表带": "22mm 快拆",
                    "兼容": "iOS 13+ / Android 8+",
                },
                ensure_ascii=False,
            ),
            "长续航健康手表，兼顾运动记录与日常穿搭。",
            12,
        ),
        (
            "COF-GO-01",
            "山野便携咖啡机",
            "生活电器",
            "山野",
            599.0,
            699.0,
            12,
            "☕",
            json.dumps(
                [
                    "支持咖啡粉与胶囊双模式",
                    "USB-C 充电，满电可萃取 8 杯",
                    "整机 680g，可拆洗水箱",
                    "15Bar 压力，户外也能喝到油脂",
                ],
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "水箱": "80ml",
                    "压力": "15Bar",
                    "重量": "680g",
                    "充电": "USB-C",
                    "配件": "粉碗 / 胶囊仓 / 收纳袋",
                },
                ensure_ascii=False,
            ),
            "为露营和差旅设计的便携意式咖啡机。",
            12,
        ),
        (
            "CHA-ERG-02",
            "云栖人体工学椅",
            "家居家具",
            "云栖",
            1599.0,
            1899.0,
            8,
            "🪑",
            json.dumps(
                [
                    "4D 扶手 + 自适应腰托",
                    "135° 后仰锁定",
                    "高回弹网布，久坐透气",
                    "静音 PU 轮，不伤地板",
                ],
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "承重": "150kg",
                    "坐高": "45–55cm",
                    "后仰": "90–135°",
                    "安装": "约 15 分钟，附工具",
                    "保修": "整椅 5 年",
                },
                ensure_ascii=False,
            ),
            "适合居家办公的人体工学座椅，提供 5 年整椅质保。",
            60,
        ),
        (
            "PWR-MAG-01",
            "轻磁 10000mAh 磁吸充电宝",
            "数码配件",
            "轻磁",
            199.0,
            259.0,
            305,
            "🔋",
            json.dumps(
                [
                    "磁吸无线 + 有线双充",
                    "10000mAh，薄至 12mm",
                    "支持 20W PD 快充",
                    "可带上飞机",
                ],
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "容量": "10000mAh",
                    "无线输出": "15W",
                    "有线输出": "20W PD",
                    "重量": "188g",
                },
                ensure_ascii=False,
            ),
            "轻巧的磁吸充电宝，通勤应急很实用。",
            12,
        ),
        (
            "HUM-WARM-01",
            "暖风无雾加湿器",
            "生活电器",
            "暖风",
            349.0,
            399.0,
            0,
            "💨",
            json.dumps(
                [
                    "无雾蒸发，不挑水质",
                    "恒湿 40%–60%",
                    "睡眠模式 28dB",
                    "上加水设计，清洗方便",
                ],
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "水箱": "4.5L",
                    "适用面积": "20–40㎡",
                    "噪音": "28dB",
                    "功率": "25W",
                },
                ensure_ascii=False,
            ),
            "适合卧室与书房的安静无雾加湿器。",
            12,
        ),
        (
            "LOCK-S1-01",
            "守御 S1 智能门锁",
            "智能家居",
            "守御",
            2199.0,
            2499.0,
            17,
            "🔐",
            json.dumps(
                [
                    "3D 人脸 + 指纹 + 密码解锁",
                    "猫眼摄像头与异常告警",
                    "支持临时密码",
                    "免费上门安装",
                ],
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "解锁": "人脸 / 指纹 / 密码 / NFC / 钥匙",
                    "锁芯": "C 级",
                    "续航": "约 8 个月",
                    "安装": "免费上门",
                },
                ensure_ascii=False,
            ),
            "带猫眼与 3D 人脸的智能门锁，含免费安装。",
            24,
        ),
    ]
    conn.executemany(
        """INSERT INTO products
        (sku,name,category,brand,price,original_price,stock,emoji,highlights,specs,description,warranty_months)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        products,
    )

    orders = [
        (
            "ORD20261118001",
            "u_1001",
            "运输中",
            899.0,
            0.0,
            899.0,
            iso(_ago(now, days=8, hours=3)),
            iso(_ago(now, days=8, hours=2)),
            iso(_ago(now, days=6)),
            None,
            iso(now + timedelta(hours=8)),
            "林小满",
            "138****6621",
            "上海市浦东新区世纪大道 100 号 2 栋 1801",
            "顺丰速运",
            "SF1438926710023",
            "已开票",
            "个人",
            "易碎品，请轻放",
        ),
        (
            "ORD20261121002",
            "u_1001",
            "已签收",
            1299.0,
            100.0,
            1199.0,
            iso(_ago(now, days=5, hours=2)),
            iso(_ago(now, days=5, hours=1, minutes=50)),
            iso(_ago(now, days=4)),
            iso(_ago(now, days=2, hours=4)),
            iso(_ago(now, days=2)),
            "林小满",
            "138****6621",
            "上海市静安区愚园路 88 弄 6 号 502",
            "京东物流",
            "JDVA00392817462",
            "可开票",
            None,
            None,
        ),
        (
            "ORD20261105003",
            "u_1001",
            "已签收",
            599.0,
            0.0,
            599.0,
            iso(_ago(now, days=21)),
            iso(_ago(now, days=21)),
            iso(_ago(now, days=18)),
            iso(_ago(now, days=14)),
            iso(_ago(now, days=14)),
            "林小满",
            "138****6621",
            "上海市徐汇区漕溪北路 331 号",
            "中通快递",
            "ZT8827310045",
            "未申请",
            None,
            None,
        ),
        (
            "ORD20261123004",
            "u_1001",
            "待付款",
            199.0,
            0.0,
            199.0,
            iso(_ago(now, hours=3)),
            None,
            None,
            None,
            None,
            "林小满",
            "138****6621",
            "上海市浦东新区世纪大道 100 号 2 栋 1801",
            None,
            None,
            "未申请",
            None,
            "订单将在 30 分钟内自动关闭",
        ),
        (
            "ORD20261112005",
            "u_1001",
            "已签收",
            1599.0,
            0.0,
            1599.0,
            iso(_ago(now, days=22)),
            iso(_ago(now, days=22)),
            iso(_ago(now, days=21)),
            iso(_ago(now, days=20)),
            iso(_ago(now, days=20)),
            "林小满",
            "138****6621",
            "上海市浦东新区世纪大道 100 号 2 栋 1801",
            "德邦快递",
            "DPK3382901745",
            "未申请",
            None,
            None,
        ),
        (
            "ORD20261125006",
            "u_1001",
            "已发货",
            5499.0,
            200.0,
            5299.0,
            iso(_ago(now, days=1, hours=4)),
            iso(_ago(now, days=1, hours=3, minutes=50)),
            iso(_ago(now, hours=12)),
            None,
            iso(now + timedelta(days=2)),
            "林小满",
            "138****6621",
            "上海市浦东新区世纪大道 100 号 2 栋 1801",
            "顺丰速运",
            "SF1438926718891",
            "未申请",
            None,
            None,
        ),
        (
            "ORD20261101007",
            "u_1002",
            "已完成",
            2199.0,
            0.0,
            2199.0,
            iso(_ago(now, days=26)),
            iso(_ago(now, days=26)),
            iso(_ago(now, days=25)),
            iso(_ago(now, days=23)),
            iso(_ago(now, days=23)),
            "周予安",
            "139****2038",
            "浙江省杭州市西湖区文三路 90 号",
            "顺丰速运",
            "SF1438926700011",
            "已开票",
            "公司",
            None,
        ),
    ]
    conn.executemany(
        """INSERT INTO orders
        (id,customer_id,status,total,discount,payable,created_at,paid_at,shipped_at,delivered_at,
         estimated_delivery,receiver,phone,address,carrier,tracking_no,invoice_status,invoice_title,note)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        orders,
    )

    items = [
        ("ORD20261118001", "AUD-AP2-BLK", "澄音 Air Pro 2 主动降噪耳机", 1, 899.0),
        ("ORD20261121002", "WAT-S3-GRY", "脉动 Watch S3 智能手表", 1, 1299.0),
        ("ORD20261105003", "COF-GO-01", "山野便携咖啡机", 1, 599.0),
        ("ORD20261123004", "PWR-MAG-01", "轻磁 10000mAh 磁吸充电宝", 1, 199.0),
        ("ORD20261112005", "CHA-ERG-02", "云栖人体工学椅", 1, 1599.0),
        ("ORD20261125006", "LAP-14P-16G", "凌越 14 Pro 轻薄本", 1, 5499.0),
        ("ORD20261101007", "LOCK-S1-01", "守御 S1 智能门锁", 2, 2199.0),
    ]
    conn.executemany(
        "INSERT INTO order_items (order_id,sku,name,qty,price) VALUES (?,?,?,?,?)",
        items,
    )

    events = []
    # Order 1: in transit, out for delivery today.
    for offset, status, desc, location in [
        (
            {"days": 6},
            "已揽收",
            "商家已发货，顺丰速运已揽收",
            "上海市青浦区",
        ),
        (
            {"days": 3},
            "运输中",
            "快件已到达【上海转运中心】",
            "上海市青浦区",
        ),
        (
            {"days": 1},
            "运输中",
            "快件已到达【上海浦东集散中心】",
            "上海市浦东新区",
        ),
        (
            {"hours": 3},
            "派送中",
            "快递员正在派送，请保持电话畅通",
            "上海市浦东新区",
        ),
    ]:
        events.append(
            (
                "ORD20261118001",
                iso(_ago(now, **offset)),
                status,
                desc,
                location,
            )
        )
    events += [
        (
            "ORD20261121002",
            iso(_ago(now, days=2, hours=4)),
            "已签收",
            "快件已签收，签收人：本人",
            "上海市静安区",
        ),
        (
            "ORD20261121002",
            iso(_ago(now, days=2, hours=8)),
            "派送中",
            "快递员正在派送",
            "上海市静安区",
        ),
        (
            "ORD20261105003",
            iso(_ago(now, days=14)),
            "已签收",
            "快件已签收，签收人：本人",
            "上海市徐汇区",
        ),
        (
            "ORD20261112005",
            iso(_ago(now, days=20)),
            "已签收",
            "快件已签收，签收人：本人",
            "上海市浦东新区",
        ),
        (
            "ORD20261125006",
            iso(_ago(now, hours=12)),
            "已发货",
            "快件已从【苏州仓】发出",
            "江苏省苏州市",
        ),
        (
            "ORD20261101007",
            iso(_ago(now, days=23)),
            "已签收",
            "快件已签收，签收人：前台",
            "浙江省杭州市",
        ),
    ]
    conn.executemany(
        "INSERT INTO logistics_events (order_id,happened_at,status,description,location) VALUES (?,?,?,?,?)",
        events,
    )
