"""将 5 个文本分类数据集转换为《数据构造指南》要求的 JSONL 训练数据格式。

输出: ~/project/datasets_jsonl/<dataset>/<split>.jsonl
幂等: 每次运行先删除对应输出目录再重新生成。
"""
import csv
import json
import os
import shutil

SRC = os.path.expanduser("~/project/datasets")
DST = os.path.expanduser("~/project/datasets_jsonl")

AG_NEWS_LABELS = {"0": "World", "1": "Sports", "2": "Business", "3": "Sci/Tech"}
EMOTION_LABELS = {"0": "sadness", "1": "joy", "2": "love", "3": "anger", "4": "fear", "5": "surprise"}
SMS_SPAM_LABELS = {"0": "ham", "1": "spam"}

AG_NEWS_DESC = {"World": "世界新闻", "Sports": "体育新闻", "Business": "商业新闻", "Sci/Tech": "科技新闻"}
EMOTION_DESC = {"sadness": "悲伤", "joy": "喜悦", "love": "爱意", "anger": "愤怒", "fear": "恐惧", "surprise": "惊讶"}
SMS_SPAM_DESC = {"ham": "正常短信", "spam": "垃圾短信"}

BANKING77_DESC = {
    "Refund_not_showing_up": "申请退款后款项未显示或未到账",
    "activate_my_card": "激活银行卡",
    "age_limit": "咨询开户或办卡的年龄限制",
    "apple_pay_or_google_pay": "使用 Apple Pay 或 Google Pay 进行支付",
    "atm_support": "ATM 机的使用支持或故障问题",
    "automatic_top_up": "设置账户自动充值",
    "balance_not_updated_after_bank_transfer": "银行转账后账户余额未更新",
    "balance_not_updated_after_cheque_or_cash_deposit": "支票或现金存入后余额未更新",
    "beneficiary_not_allowed": "添加或转账给收款人不被允许",
    "cancel_transfer": "取消已发起的转账",
    "card_about_to_expire": "银行卡即将到期的处理",
    "card_acceptance": "咨询哪些商户或场景可以刷卡",
    "card_arrival": "咨询银行卡寄送或到达情况",
    "card_delivery_estimate": "咨询银行卡寄送的预计时间",
    "card_linking": "绑定或关联银行卡",
    "card_not_working": "银行卡无法正常使用",
    "card_payment_fee_charged": "刷卡支付被收取额外手续费",
    "card_payment_not_recognised": "刷卡交易记录查询不到或未识别",
    "card_payment_wrong_exchange_rate": "刷卡支付适用的汇率有误",
    "card_swallowed": "银行卡被 ATM 机吞没",
    "cash_withdrawal_charge": "取现被收取手续费",
    "cash_withdrawal_not_recognised": "取现交易查询不到或未识别",
    "change_pin": "修改银行卡 PIN 码",
    "compromised_card": "怀疑银行卡信息泄露或被盗用",
    "contactless_not_working": "非接触式刷卡（闪付）无法使用",
    "country_support": "咨询服务支持哪些国家或地区",
    "declined_card_payment": "刷卡支付被拒绝",
    "declined_cash_withdrawal": "取现请求被拒绝",
    "declined_transfer": "转账请求被拒绝",
    "direct_debit_payment_not_recognised": "自动扣款交易查询不到或未识别",
    "disposable_card_limits": "一次性虚拟卡的额度限制",
    "edit_personal_details": "修改账户个人信息",
    "exchange_charge": "货币兑换的手续费",
    "exchange_rate": "咨询货币兑换汇率",
    "exchange_via_app": "在应用内进行货币兑换",
    "extra_charge_on_statement": "账单上出现不明额外扣费",
    "failed_transfer": "转账执行失败",
    "fiat_currency_support": "咨询支持哪些法定货币",
    "get_disposable_virtual_card": "获取一次性虚拟卡",
    "get_physical_card": "领取或办理实体卡",
    "getting_spare_card": "申请备用银行卡",
    "getting_virtual_card": "申请虚拟卡",
    "lost_or_stolen_card": "银行卡丢失或被盗的处理",
    "lost_or_stolen_phone": "手机丢失或被盗的处理",
    "order_physical_card": "订购实体银行卡",
    "passcode_forgotten": "忘记登录密码",
    "pending_card_payment": "刷卡支付处于待处理状态",
    "pending_cash_withdrawal": "取现处于待处理状态",
    "pending_top_up": "充值处于待处理状态",
    "pending_transfer": "转账处于待处理状态",
    "pin_blocked": "PIN 码被锁定",
    "receiving_money": "收款相关问题",
    "request_refund": "申请退款",
    "reverted_card_payment?": "刷卡支付被撤销或退回",
    "supported_cards_and_currencies": "咨询支持的卡种和货币种类",
    "terminate_account": "注销或关闭账户",
    "top_up_by_bank_transfer_charge": "通过银行转账充值的手续费",
    "top_up_by_card_charge": "用银行卡充值的手续费",
    "top_up_by_cash_or_cheque": "用现金或支票为账户充值",
    "top_up_failed": "充值操作失败",
    "top_up_limits": "充值的额度限制",
    "top_up_reverted": "充值被撤销或退回",
    "topping_up_by_card": "如何用银行卡为账户充值",
    "transaction_charged_twice": "同一笔交易被重复扣款",
    "transfer_fee_charged": "转账被收取手续费",
    "transfer_into_account": "如何向账户内转入资金",
    "transfer_not_received_by_recipient": "收款人未收到转账款项",
    "transfer_timing": "咨询转账的到账时间",
    "unable_to_verify_identity": "无法完成身份验证",
    "verify_my_identity": "验证用户本人身份",
    "verify_source_of_funds": "验证资金来源",
    "verify_top_up": "验证或确认充值操作",
    "virtual_card_not_working": "虚拟卡无法正常使用",
    "visa_or_mastercard": "咨询 Visa 或 Mastercard 卡的相关问题",
    "why_verify_identity": "咨询为什么需要进行身份验证",
    "wrong_amount_of_cash_received": "取现拿到的现金金额不符",
    "wrong_exchange_rate_for_cash_withdrawal": "取现适用的汇率有误",
}

CLINC_DESC = {
    "accept_reservations": "接受或确认预订",
    "account_blocked": "账户被锁定或冻结",
    "alarm": "设置闹钟",
    "application_status": "查询申请的处理进度",
    "apr": "咨询信用卡年化利率",
    "are_you_a_bot": "询问对方是不是机器人",
    "balance": "查询账户余额",
    "bill_balance": "查询账单金额",
    "bill_due": "查询账单到期日",
    "book_flight": "预订机票",
    "book_hotel": "预订酒店",
    "calculator": "使用计算器进行计算",
    "calendar": "查看日历日程",
    "calendar_update": "添加或修改日历事项",
    "calories": "查询食物热量",
    "cancel": "取消某项正在进行的操作",
    "cancel_reservation": "取消已有预订",
    "car_rental": "租车",
    "card_declined": "银行卡支付被拒",
    "carry_on": "咨询随身行李的规定",
    "change_accent": "更换语音助手的口音",
    "change_ai_name": "给语音助手改名字",
    "change_language": "切换语音助手的语言",
    "change_speed": "调整语音播放速度",
    "change_user_name": "修改用户名",
    "change_volume": "调节音量",
    "confirm_reservation": "确认预订的详细信息",
    "cook_time": "查询烹饪所需时间",
    "credit_limit": "查询信用卡额度",
    "credit_limit_change": "申请提高或调整信用额度",
    "credit_score": "查询信用评分",
    "current_location": "查询当前所在位置",
    "damaged_card": "银行卡损坏的处理",
    "date": "查询当前日期",
    "definition": "查询某个词或概念的定义",
    "direct_deposit": "设置工资或款项直接存入账户",
    "directions": "查询导航路线",
    "distance": "查询两地之间的距离",
    "do_you_have_pets": "询问语音助手是否养宠物",
    "exchange_rate": "查询货币兑换汇率",
    "expiration_date": "查询卡片或证件的有效期",
    "find_phone": "查找我的手机",
    "flight_status": "查询航班状态",
    "flip_coin": "抛硬币",
    "food_last": "查询食物可以保存多久",
    "freeze_account": "主动冻结账户",
    "fun_fact": "讲一个有趣的事实",
    "gas": "查询附近加油站或油价",
    "gas_type": "咨询应该加哪种汽油",
    "goodbye": "道别",
    "greeting": "打招呼或问候",
    "how_busy": "查询某地的拥挤或繁忙程度",
    "how_old_are_you": "询问语音助手的年龄",
    "improve_credit_score": "咨询如何提高信用评分",
    "income": "查询收入情况",
    "ingredient_substitution": "咨询食材的替代选择",
    "ingredients_list": "查询菜谱所需的配料",
    "insurance": "保险相关咨询",
    "insurance_change": "更改保险方案",
    "interest_rate": "查询存贷款利率",
    "international_fees": "咨询国际交易手续费",
    "international_visa": "咨询出国签证",
    "jump_start": "汽车电瓶亏电时搭电启动",
    "last_maintenance": "查询车辆上次保养时间",
    "lost_luggage": "行李丢失的处理",
    "make_call": "拨打电话",
    "maybe": "表示不确定或可能",
    "meal_suggestion": "求推荐吃什么",
    "meaning_of_life": "询问人生的意义",
    "measurement_conversion": "度量单位换算",
    "meeting_schedule": "查询会议安排",
    "min_payment": "查询信用卡最低还款额",
    "mpg": "查询汽车的油耗",
    "new_card": "申请新银行卡",
    "next_holiday": "查询下一个节假日",
    "next_song": "播放下一首音乐",
    "no": "否定回答",
    "nutrition_info": "查询食物的营养成分",
    "oil_change_how": "咨询如何更换机油",
    "oil_change_when": "咨询何时需要更换机油",
    "order": "下单购买或点餐",
    "order_checks": "订购支票簿",
    "order_status": "查询订单状态",
    "pay_bill": "支付账单",
    "payday": "查询发薪日",
    "pin_change": "修改银行卡 PIN 码",
    "play_music": "播放音乐",
    "plug_type": "咨询目的地的电源插座类型",
    "pto_balance": "查询剩余带薪休假天数",
    "pto_request": "申请带薪休假",
    "pto_request_status": "查询休假申请的处理状态",
    "pto_used": "查询已使用的带薪休假",
    "recipe": "查询菜谱",
    "redeem_rewards": "兑换积分奖励",
    "reminder": "设置提醒事项",
    "reminder_update": "修改已有提醒",
    "repeat": "要求重复一遍刚才的内容",
    "replacement_card_duration": "咨询补办银行卡需要多久",
    "report_fraud": "举报欺诈交易",
    "report_lost_card": "挂失丢失的银行卡",
    "reset_settings": "恢复默认设置",
    "restaurant_reservation": "预订餐厅座位",
    "restaurant_reviews": "查询餐厅评价",
    "restaurant_suggestion": "求推荐餐厅",
    "rewards_balance": "查询积分余额",
    "roll_dice": "掷骰子",
    "rollover_401k": "咨询 401k 退休金账户的转存",
    "routing": "查询银行路由号码",
    "schedule_maintenance": "预约车辆保养",
    "schedule_meeting": "安排会议",
    "share_location": "分享自己的位置",
    "shopping_list": "查看购物清单",
    "shopping_list_update": "添加或修改购物清单",
    "smart_home": "控制智能家居设备",
    "spelling": "查询单词的拼写",
    "spending_history": "查询消费记录",
    "sync_device": "同步设备数据",
    "taxes": "税务相关咨询",
    "tell_joke": "讲一个笑话",
    "text": "发送短信",
    "thank_you": "表达感谢",
    "time": "查询当前时间",
    "timer": "设置倒计时",
    "timezone": "查询时区信息",
    "tire_change": "更换轮胎",
    "tire_pressure": "查询轮胎胎压",
    "todo_list": "查看待办事项列表",
    "todo_list_update": "添加或修改待办事项",
    "traffic": "查询路况",
    "transactions": "查询账户交易记录",
    "transfer": "进行资金转账",
    "translate": "翻译词句",
    "travel_alert": "设置或查询旅行提醒",
    "travel_notification": "向银行报备旅行出行",
    "travel_suggestion": "求旅行目的地或行程建议",
    "uber": "呼叫 Uber 打车",
    "update_playlist": "更新播放列表",
    "user_name": "查询当前用户名",
    "vaccines": "疫苗相关咨询",
    "w2": "查询 W2 税表",
    "weather": "查询天气",
    "what_are_your_hobbies": "询问语音助手的兴趣爱好",
    "what_can_i_ask_you": "询问语音助手能做什么",
    "what_is_your_name": "询问语音助手的名字",
    "what_song": "查询正在播放的歌曲",
    "where_are_you_from": "询问语音助手来自哪里",
    "whisper_mode": "开启或关闭轻声模式",
    "who_do_you_work_for": "询问语音助手为谁服务",
    "who_made_you": "询问语音助手的开发者是谁",
    "yes": "肯定回答",
    "oos": "域外或不相关的请求",
}


def read_csv_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        return header, [row for row in reader if row]


def make_criteria(candidate_ids, descriptions):
    return {cid: descriptions[cid] for cid in candidate_ids}


def convert_dataset(name, task_tag, splits, instructions, candidate_ids, descriptions, label_of_row, src_dir=None, noul=None):
    """splits: [(split_name, filename)]，序号跨 split 从 0 连续递增。

    问题 ID = <数据集名>-<6位全局序号>-<语料级任务标签>，任务标签为数据集内常量。
    noul: 非 None 时按指南 noul 规范输出（二元 true/false 判断），值为
    {"instructions": ..., "criteria": {"false": ..., "true": ...}, "true_label": <映射到 "true" 的样本标签>}。
    """
    out_dir = os.path.join(DST, name)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    if noul is not None:
        question = {"type": "noul", "instructions": noul["instructions"], "criteria": noul["criteria"]}
    else:
        question = {
            "type": "choice",
            "instructions": instructions,
            "criteria": make_criteria(candidate_ids, descriptions),
        }
    stats = {}
    seq = 0
    for split_name, filename in splits:
        header, rows = read_csv_rows(os.path.join(SRC, src_dir or name, filename))
        out_path = os.path.join(out_dir, f"{split_name}.jsonl")
        with open(out_path, "w", encoding="utf-8") as out:
            for row in rows:
                state, label = label_of_row(header, row)
                assert label in descriptions, f"{name}: 未覆盖的类别 {label!r}"
                qid = f"{name}-{seq:06d}-{task_tag}"
                if noul is not None:
                    is_true = label == noul["true_label"]
                    probs = {"false": (0.0 if is_true else 1.0), "true": (1.0 if is_true else 0.0)}
                else:
                    probs = {cid: (1.0 if cid == label else 0.0) for cid in candidate_ids}
                record = {
                    "state": state,
                    "questions": {qid: question},
                    "gold": {qid: {"probabilities": probs}},
                }
                out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                seq += 1
        stats[split_name] = len(rows)
    return stats


def main():
    os.makedirs(DST, exist_ok=True)

    configs = [
        (
            "ag_news",
            "news",
            [("train", "train.csv"), ("test", "test.csv")],
            "判断这条新闻属于哪个类别",
            ["World", "Sports", "Business", "Sci/Tech"],
            AG_NEWS_DESC,
            lambda h, r: (r[h.index("text")], AG_NEWS_LABELS[r[h.index("label")]]),
        ),
        (
            "emotion",
            "emotion",
            [("train", "train.csv"), ("validation", "validation.csv"), ("test", "test.csv")],
            "判断这段文字表达的主要情绪",
            ["sadness", "joy", "love", "anger", "fear", "surprise"],
            EMOTION_DESC,
            lambda h, r: (r[h.index("text")], EMOTION_LABELS[r[h.index("label")]]),
        ),
        (
            "sms_spam",
            "spam_filtering",
            [("train", "train.csv")],
            "判断这条短信属于哪个类别",
            ["ham", "spam"],
            SMS_SPAM_DESC,
            lambda h, r: (r[h.index("sms")], SMS_SPAM_LABELS[r[h.index("label")]]),
            None,
            {
                "instructions": "判断这条短信是否是垃圾短信",
                "criteria": {"false": "正常短信", "true": "垃圾短信"},
                "true_label": "spam",
            },
        ),
        (
            "banking77",
            "banking",
            [("train", "train.csv"), ("test", "test.csv")],
            "判断这条客户消息属于哪个银行服务意图",
            sorted(BANKING77_DESC),
            BANKING77_DESC,
            lambda h, r: (r[h.index("text")], r[h.index("category")]),
        ),
        (
            "clinc_oos_plus",
            "assistant_intent",
            [("train", "train.csv"), ("validation", "validation.csv"), ("test", "test.csv")],
            "判断这条用户指令属于哪个意图",
            sorted(CLINC_DESC),
            CLINC_DESC,
            lambda h, r: (r[h.index("text")], r[h.index("intent")]),
            "clinc_oos_plus",
        ),
        (
            "clinc150",
            "assistant_intent",
            [("train", "train_no_oos.csv"), ("validation", "validation_no_oos.csv"), ("test", "test_no_oos.csv")],
            "判断这条用户指令属于哪个意图",
            sorted(cid for cid in CLINC_DESC if cid != "oos"),
            CLINC_DESC,
            lambda h, r: (r[h.index("text")], r[h.index("intent")]),
            "clinc_oos_plus",
        ),
    ]

    for cfg in configs:
        name, task_tag, splits, instructions, cand_ids, desc, label_fn = cfg[:7]
        src_dir = cfg[7] if len(cfg) > 7 else None
        noul = cfg[8] if len(cfg) > 8 else None
        stats = convert_dataset(name, task_tag, splits, instructions, cand_ids, desc, label_fn, src_dir, noul)
        print(name, stats, "total", sum(stats.values()))


if __name__ == "__main__":
    main()
