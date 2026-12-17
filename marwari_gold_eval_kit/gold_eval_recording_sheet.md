# Marwari Farmer Gold Eval — 100-Clip Recording Sheet

> **Strict Zero-Leakage Rule:** These 100 human-recorded clips are **NEVER** used for training or prompt tuning. They are held out strictly for final Layer-1/2/3 evaluation and Cohen's $\kappa$ judge calibration.

## Recording Guidelines (Phone Mic)
- Speak naturally at normal conversational Marwari pace (do not over-enunciate like a newsreader).
- Hold your phone ~15–20 cm away; light natural room ambience is fine (realistic for farmers).
- Leave ~0.3 seconds of silence before starting and after finishing each sentence.
- Save files into `marwari_gold_eval_kit/audio/` named by ID (e.g., `gold_001.wav` or `gold_001.m4a`).
- Aim for **2–3 speakers** across the full 100 clips (record Batch #1 as `spk_01`, and ask family/friends to record slices of Batch #2 as `spk_02`/`spk_03` — update `speaker_id` in `marwari_gold_100_prompts.jsonl` if you split speakers).

### Verify & Push to Hugging Face (Private)
```bash
.venv/bin/python marwari_gold_eval_kit/pack_gold_dataset.py --dry-run
.venv/bin/python marwari_gold_eval_kit/pack_gold_dataset.py --repo Ved-iitm/marwari-farmer-voice-eval-100
```

---

## Batch #1 — 30 Starter Clips (Target: Dec 17)

| Done | ID | Intent | Difficulty | Marwari Prompt (Read Aloud) | English Gloss |
|---|---|---|---|---|---|
| [ ] | `gold_001` | `mandi_price` | `clean_core` | आज नागौर मंडी में जीरा रो भाव कांई चाल रह्यो है? | What is today's cumin price in Nagaur mandi? |
| [ ] | `gold_002` | `mandi_price` | `clean_core` | मेड़ता मंडी में ईसबगोल कतरो रुपया क्विंटल बिक रह्यो है? | What is the per-quintal price of psyllium husk in Merta mandi? |
| [ ] | `gold_003` | `mandi_price` | `clean_core` | जोधपुर मंडी में बाजरी रो आज रो भाव बताओ सा। | Tell me today's pearl millet price in Jodhpur mandi. |
| [ ] | `gold_004` | `mandi_price` | `clean_core` | बीकानेर मंडी में ग्वार रो भाव बढ़्यो है के घट्यो है? | Has guar price risen or fallen in Bikaner mandi? |
| [ ] | `gold_005` | `mandi_price` | `clean_core` | नोखा मंडी में मोठ अर मूंग रो ताजा भाव कांई है? | What are the latest moth bean and moong prices in Nokha mandi? |
| [ ] | `gold_006` | `mandi_price` | `clean_core` | पाली मंडी में सरसों रो ऊंचो भाव कतरो गयो आज? | What was the highest mustard price in Pali mandi today? |
| [ ] | `gold_007` | `mandi_price` | `clean_core` | बाड़मेर में जीरा रो भाव नागौर सूं ज्यादा है के कम? | Is cumin price in Barmer higher or lower than Nagaur? |
| [ ] | `gold_008` | `mandi_price` | `clean_core` | सोजत मंडी में मेहंदी रो आज रो रेट बताओ। | Tell me today's henna rate in Sojat mandi. |
| [ ] | `gold_009` | `mandi_price` | `clean_core` | श्रीगंगानगर मंडी में गेहूं अर नरमा कपास रो भाव कांई है? | What is the price of wheat and cotton in Sri Ganganagar mandi? |
| [ ] | `gold_010` | `mandi_price` | `clean_core` | फलोदी मंडी में मूंगफली रो भाव कतरो चाल रह्यो है? | What is the groundnut price in Phalodi mandi? |
| [ ] | `gold_031` | `weather_forecast` | `clean_core` | काले सवेरे जोधपुर जिला में मेह आवेलो कांई? | Will it rain in Jodhpur district tomorrow morning? |
| [ ] | `gold_032` | `weather_forecast` | `clean_core` | आज नागौर में मौसम कैसो रहसी, बादळ है के धूप? | How will the weather be in Nagaur today, cloudy or sunny? |
| [ ] | `gold_033` | `weather_forecast` | `clean_core` | आवण वाळा तीन दिन में बीकानेर में आंधी या बारिश री चेतावनी है कांई? | Is there any dust storm or rain alert in Bikaner over the next 3 days? |
| [ ] | `gold_034` | `weather_forecast` | `dialect_heavy` | बाड़मेर में आज रात ने पाळो पड़ण रो डर है कांई? | Is there risk of frost in Barmer tonight? |
| [ ] | `gold_035` | `weather_forecast` | `dialect_heavy` | जीरा री कटाई करनी है, जैसलमेर में आवण वाळा पांच दिन मेह तो कोनी आवैलो? | Need to harvest cumin; will it rain in Jaisalmer in the next 5 days? |
| [ ] | `gold_036` | `weather_forecast` | `dialect_heavy` | पाली में आज भयंकर लू चालसी कांई, तापमान कतरो जासी? | Will there be severe heatwave in Pali today, how high will temp go? |
| [ ] | `gold_051` | `govt_scheme` | `clean_core` | म्हारी पीएम-किसान री किस्त खातो में आई के कोनी, कियां चेक करूं? | How do I check if my PM-KISAN installment has arrived in my account? |
| [ ] | `gold_052` | `govt_scheme` | `clean_core` | पीएम-किसान सम्मान निधि री अगली दो हजार री किस्त कद आवसी? | When will the next 2000-rupee PM-KISAN installment arrive? |
| [ ] | `gold_053` | `govt_scheme` | `clean_core` | ओळा पड्या सूं फसल खराब हो गी, प्रधानमंत्री फसल बीमा रो क्लेम कियां करूं? | Hailstorm damaged my crop, how do I file a PMFBY crop insurance claim? |
| [ ] | `gold_054` | `govt_scheme` | `numeral_heavy` | फसल खराब होवण के कित्ता घंटा के अंदर बीमा कंपनी ने सूचना देणी पड़ै है? | Within how many hours of crop damage must the insurance company be informed? |
| [ ] | `gold_055` | `govt_scheme` | `clean_core` | राजस्थान तारबंदी योजना में खेत री बाड़ लगावण पे कितनी सब्सिडी मिलै है? | How much subsidy is given for field fencing under Rajasthan Tarbandi Yojana? |
| [ ] | `gold_056` | `govt_scheme` | `clean_core` | कुसुम योजना में सोलर पंप लगावण खातिर कांई कांई कागज चाहिजे? | What documents are required to apply for a solar pump under PM-KUSUM? |
| [ ] | `gold_057` | `govt_scheme` | `clean_core` | किसान क्रेडिट कार्ड बनवावण खातिर ब्याज दर कितनी लागै है? | What is the interest rate on Kisan Credit Card loans? |
| [ ] | `gold_058` | `govt_scheme` | `dialect_heavy` | म्हारे खेत में डिग्गी बणावणी है, राजस्थान सरकार सूं अनुदान कतरो मिलसी? | I want to build a farm pond (diggi) in my field, how much subsidy does Rajasthan govt give? |
| [ ] | `gold_076` | `crop_advisory` | `clean_core` | जीरा री फसल में चरमा रोग यानी झुलसा लाग गयो है, कांई उपाय करूं? | Blight disease (charma rog) has hit my cumin crop, what should I do? |
| [ ] | `gold_077` | `crop_advisory` | `dialect_heavy` | म्हारी सरसों में चेपा यानी मोयला लाग गयो है, बचाव खातिर कांई छिड़कूं? | Aphids (chepa/moyla) attacked my mustard crop, what should I spray? |
| [ ] | `gold_078` | `crop_advisory` | `clean_core` | जीरा री बुवाई खातिर सबसे बढ़िया समय अर बीज दर कितनी है? | What is the best sowing time and seed rate for cumin? |
| [ ] | `gold_091` | `clarify` | `ambiguous` | आज रो भाव कांई चाल रह्यो है? | What is today's price? (Missing crop AND mandi -> must ask clarifying question!) |
| [ ] | `gold_092` | `clarify` | `ambiguous` | कल मेह आवेलो कांई? | Will it rain tomorrow? (Missing district -> must ask which district!) |
| [ ] | `gold_093` | `clarify` | `ambiguous` | नागौर मंडी रो भाव बताओ सा। | Tell me Nagaur mandi price. (Missing crop -> must ask which crop!) |

---

## Batch #2 — Remaining 70 Clips (Target: Dec 19)

### `mandi_price` (20 clips)

| Done | ID | Difficulty | Marwari Prompt (Read Aloud) | English Gloss |
|---|---|---|---|---|
| [ ] | `gold_011` | `dialect_heavy` | आज म्हांके नागौर में जीरा री बोली कतरा पे खुली सा? | At what rate did cumin bidding open in our Nagaur today? |
| [ ] | `gold_012` | `dialect_heavy` | काल री तुलना में आज बीकानेर मंडी में चणा रो भाव कित्तो ऊंचो है? | Compared to yesterday, how much higher is gram price in Bikaner mandi today? |
| [ ] | `gold_013` | `dialect_heavy` | मेड़ता में सौंप अर जीरा रो भाव एक साथ बता देजो। | Tell me fennel and cumin prices in Merta together. |
| [ ] | `gold_014` | `dialect_heavy` | जालोर मंडी में ईसबगोल बेचणो है, आज रो कम सूं कम भाव कांई है? | I want to sell isabgol in Jalore mandi, what is today's minimum price? |
| [ ] | `gold_015` | `dialect_heavy` | जैसलमेर में बाजरी रो सरकारी समर्थन मूल्य कतरो मिल रह्यो है? | What government MSP is being paid for bajra in Jaisalmer? |
| [ ] | `gold_016` | `numeral_heavy` | मेरे कन्ने पंद्रह क्विंटल जीरा है, नागौर मंडी के आज के भाव सूं कित्ता रुपया बणसी? | I have 15 quintals of cumin, how much will it fetch at today's Nagaur price? |
| [ ] | `gold_017` | `numeral_heavy` | बीस बोरी सरसों बेचणी है जोधपुर मंडी में, आज रो औसत भाव बताओ। | I have to sell 20 bags of mustard in Jodhpur mandi, tell me today's average rate. |
| [ ] | `gold_018` | `numeral_heavy` | अजमेर मंडी में जौ रो भाव दो हजार सूं ऊपर है के नीचे? | Is barley price in Ajmer mandi above or below 2000? |
| [ ] | `gold_019` | `numeral_heavy` | कोटा मंडी में सोयाबीन अर धनिया रो आज रो भाव कतरो है? | What are soybean and coriander prices in Kota mandi today? |
| [ ] | `gold_020` | `numeral_heavy` | सीकर मंडी में प्याज रो भाव पच्चीस रुपया किलो सूं ज्यादा है कांई? | Is onion price in Sikar mandi above 25 rupees per kg? |
| [ ] | `gold_021` | `code_mixed` | आज जोधपुर मंडी में jeera का maximum और minimum rate क्या है? | What is today's max and min rate of jeera in Jodhpur mandi? |
| [ ] | `gold_022` | `code_mixed` | ईं रबी सीजन में गेहूं रो MSP rate सरकार कतरो तय कियो है? | What MSP rate has the govt set for wheat this rabi season? |
| [ ] | `gold_023` | `code_mixed` | बाड़मेर मंडी में guar gum रो भाव पिछला हफ्ता सूं तेज है के मंदा? | Is guar price in Barmer mandi stronger or weaker than last week? |
| [ ] | `gold_024` | `code_mixed` | नागौर मंडी में आज मूंग रो average price कतरो चाल रह्यो है? | What is today's average moong price in Nagaur mandi? |
| [ ] | `gold_025` | `code_mixed` | बीकानेर में मोठ अर मूंगफली री arrival कितनी हुई आज? | How much moth and groundnut arrival happened in Bikaner today? |
| [ ] | `gold_026` | `clean_core` | चूरू मंडी में चणा रो आज रो भाव कांई है? | What is today's gram price in Churu mandi? |
| [ ] | `gold_027` | `clean_core` | हनुमानगढ़ मंडी में धान अर कपास रो भाव बताओ। | Tell me paddy and cotton prices in Hanumangarh mandi. |
| [ ] | `gold_028` | `dialect_heavy` | जोधपुर री मंडी में मतीरा अर प्याज रो भाव कांई चाल रह्यो है? | What are watermelon and onion prices in Jodhpur mandi? |
| [ ] | `gold_029` | `dialect_heavy` | सुमेरपुर मंडी में सरसों अर अरंडी रो ताजा भाव बताओ सा। | Tell me fresh mustard and castor prices in Sumerpur mandi. |
| [ ] | `gold_030` | `numeral_heavy` | पांच क्विंटल ईसबगोल नागौर में बेचूं के मेड़ता में, कठै भाव बढ़िया है? | Should I sell 5 quintals of isabgol in Nagaur or Merta, where is the rate better? |

### `weather_forecast` (14 clips)

| Done | ID | Difficulty | Marwari Prompt (Read Aloud) | English Gloss |
|---|---|---|---|---|
| [ ] | `gold_037` | `clean_core` | सीकर में आज शाम ने ओळा पड़ण री संभावना है कांई? | Is there a chance of hailstorm in Sikar this evening? |
| [ ] | `gold_038` | `clean_core` | चूरू में आज रात को न्यूनतम तापमान कतरो डिग्री रहसी? | What will the minimum temperature in Churu be tonight? |
| [ ] | `gold_039` | `code_mixed` | जालोर में इस week का weather forecast बताओ, दवाई छिड़कनी है। | Tell me this week's weather forecast in Jalore, I need to spray medicine. |
| [ ] | `gold_040` | `numeral_heavy` | फलोदी में आज हवा री रफ्तार बीस किलोमीटर सूं तेज रहसी कांई? | Will wind speed in Phalodi exceed 20 km/h today? |
| [ ] | `gold_041` | `clean_core` | श्रीगंगानगर में कल सुबह कोहरा रहसी के साफ मौसम? | Will it be foggy or clear in Sri Ganganagar tomorrow morning? |
| [ ] | `gold_042` | `dialect_heavy` | मेड़ता कानी मावठ री बारिश कद तक आवण री उम्मीद है? | When is winter rain (mavath) expected around Merta? |
| [ ] | `gold_043` | `clean_core` | अजमेर जिला में अगले दो दिन बारिश होसी के नहीं? | Will it rain in Ajmer district in the next two days? |
| [ ] | `gold_044` | `clean_core` | कोटा में आज आर्द्रता अर तापमान कतरो है? | What are the humidity and temperature in Kota today? |
| [ ] | `gold_045` | `dialect_heavy` | म्हारे खेत में सिंचाई करणी है, बाड़मेर में काले तेज हवा तो कोनी चालसी? | I need to irrigate my field, will strong winds blow in Barmer tomorrow? |
| [ ] | `gold_046` | `code_mixed` | जोधपुर में आज IMD का कोई yellow या orange alert है क्या? | Is there any IMD yellow or orange alert in Jodhpur today? |
| [ ] | `gold_047` | `numeral_heavy` | हनुमानगढ़ में तापमान चार डिग्री सूं नीचे जासी कांई, सरसों बचाणी है। | Will temp drop below 4 degrees in Hanumangarh, need to protect mustard. |
| [ ] | `gold_048` | `clean_core` | सिरोही में आज रात मौसम कैसो रहसी? | How will the weather be in Sirohi tonight? |
| [ ] | `gold_049` | `dialect_heavy` | नोखा में काले धूळ भरी आंधी आवण रो अंदेशो है कांई? | Is there a forecast of dust storm in Nokha tomorrow? |
| [ ] | `gold_050` | `clean_core` | नागौर में इस हफ्ता बारिश री कितनी परसेंट संभावना है? | What is the percentage chance of rain in Nagaur this week? |

### `govt_scheme` (17 clips)

| Done | ID | Difficulty | Marwari Prompt (Read Aloud) | English Gloss |
|---|---|---|---|---|
| [ ] | `gold_059` | `dialect_heavy` | फव्वारा सिंचाई यानी स्प्रिंकलर सेट लेवण पे सब्सिडी खातिर आवेदन कठै करूं? | Where do I apply for sprinkler irrigation subsidy? |
| [ ] | `gold_060` | `code_mixed` | पीएम-किसान में e-KYC पूरा करवाणो जरूरी है क्या, ई-मित्र सूं हो जासी? | Is e-KYC mandatory for PM-KISAN, can it be done at e-Mitra? |
| [ ] | `gold_061` | `numeral_heavy` | रबी फसल खातिर फसल बीमा रो प्रीमियम कतरो परसेंट लागै है? | What percentage premium is charged for Rabi crops under PMFBY? |
| [ ] | `gold_062` | `numeral_heavy` | खरीफ फसल बीमा में किसान ने दो परसेंट प्रीमियम देणो पड़ै है के डेढ़ परसेंट? | For Kharif insurance does the farmer pay 2% or 1.5% premium? |
| [ ] | `gold_063` | `clean_core` | राजस्थान मुख्यमंत्री किसान सम्मान निधि में अतिरिक्त कतरो रुपया मिलै है? | How much extra money is given under Rajasthan CM Kisan Samman Nidhi? |
| [ ] | `gold_064` | `clean_core` | मृदा स्वास्थ्य कार्ड यानी मिट्टी री जांच फ्री में कठै होवै है? | Where can I get free soil testing for a Soil Health Card? |
| [ ] | `gold_065` | `dialect_heavy` | मेरी जमीन डेढ़ हेक्टेयर है, तारबंदी योजना रो फायदो मिल जासी कांई? | My land is 1.5 hectares, am I eligible for Tarbandi Yojana? |
| [ ] | `gold_066` | `code_mixed` | राज किसान साथी portal पे ट्रैक्टर या कृषि यंत्र सब्सिडी रो फॉर्म कद खुलसी? | When do tractor/farm equipment subsidy forms open on Raj Kisan Sathi portal? |
| [ ] | `gold_067` | `numeral_heavy` | पांच हॉर्सपावर सोलर पंप खातिर किसान ने कतरो हिस्सा खुद भरनो पड़ै है? | For a 5 HP solar pump, what share must the farmer pay? |
| [ ] | `gold_068` | `clean_core` | केसीसी लोन समय पे चुका देवण सूं ब्याज में कितनी छूट मिलै है? | How much interest subvention is given for timely KCC loan repayment? |
| [ ] | `gold_069` | `dialect_heavy` | फसल बीमा रो टोल फ्री नंबर कांई है, म्हारी जीरा री फसल पाळा सूं जळ गी। | What is the crop insurance toll-free number, my cumin crop burned from frost. |
| [ ] | `gold_070` | `code_mixed` | आधार seeding बैंक खातो सूं लिंक कोनी हुयो, पीएम-किसान री किस्त रुक गी। | Aadhaar seeding isn't linked to my bank account and my PM-KISAN installment stopped. |
| [ ] | `gold_071` | `clean_core` | पशुधन बीमा योजना में गाय भैंस रो बीमा कियां करवावां? | How do we get cattle insured under the Livestock Insurance Scheme? |
| [ ] | `gold_072` | `dialect_heavy` | खेत में फार्म पौंड खोदण खातिर कम सूं कम कितनी जमीन होणी चाहिजे? | What is the minimum land needed to apply for farm pond subsidy? |
| [ ] | `gold_073` | `numeral_heavy` | तीन लाख तक के किसान क्रेडिट कार्ड लोन पे कित्तो ब्याज लागै है? | What is the interest rate on KCC loans up to 3 lakh rupees? |
| [ ] | `gold_074` | `clean_core` | गोपाल क्रेडिट कार्ड योजना राजस्थान में किणने मिलै है? | Who is eligible for Gopal Credit Card scheme in Rajasthan? |
| [ ] | `gold_075` | `code_mixed` | पीएम-किसान में land record verification pending बता रह्यो है, कांई करूं? | PM-KISAN shows land record verification pending, what should I do? |

### `crop_advisory` (12 clips)

| Done | ID | Difficulty | Marwari Prompt (Read Aloud) | English Gloss |
|---|---|---|---|---|
| [ ] | `gold_079` | `dialect_heavy` | ईसबगोल री फसल में उखटा रोग आ रह्यो है, जड़ सूख रही है, कांई करूं? | Wilt disease is drying the roots of my isabgol crop, what do I do? |
| [ ] | `gold_080` | `clean_core` | गेहूं में पहली सिंचाई बुवाई के कित्ता दिन बाद करणी चाहिजे? | After how many days of sowing should the first irrigation be given to wheat? |
| [ ] | `gold_081` | `dialect_heavy` | खेत में दीमक बहुत लाग रही है, चणा री फसल बचावण रो देसी या दवा उपाय बताओ। | Termites are heavily attacking my gram crop, suggest a remedy. |
| [ ] | `gold_082` | `clean_core` | पाळा सूं जीरा अर सरसों ने बचावण खातिर सल्फर रो छिड़काव कियां करां? | How should we spray sulphur to protect cumin and mustard from frost? |
| [ ] | `gold_083` | `clean_core` | बाजरी में जोगिया रोग यानी हरित बाली रोग री पहचान अर रोकथाम बताओ। | How to identify and prevent downy mildew (jogiya rog) in bajra? |
| [ ] | `gold_084` | `code_mixed` | जीरा में यूरिया और DAP खाद की सही मात्रा प्रति हेक्टेयर कितनी है? | What is the right dose of Urea and DAP fertilizer per hectare for cumin? |
| [ ] | `gold_085` | `dialect_heavy` | मूंग में पीळो मोजेक रोग आ गयो, पत्ता पीळा पड़ रिया है, कांई दवाई डालूं? | Yellow mosaic virus hit my moong, leaves are turning yellow, what to apply? |
| [ ] | `gold_086` | `clean_core` | ग्वार री कम पानी में पकण वाळी बढ़िया किस्म कुणसी है? | Which is the best drought-tolerant variety of guar? |
| [ ] | `gold_087` | `clean_core` | सरसों री फसल कद काटणी चाहिजे ताकि दाणा नहीं झड़ै? | When should mustard be harvested so grains don't shatter? |
| [ ] | `gold_088` | `code_mixed` | ड्रिप irrigation सूं अनार या जीरा में पानी कतरो बचै है? | How much water does drip irrigation save in pomegranate or cumin? |
| [ ] | `gold_089` | `dialect_heavy` | कपास में गुलाबी सुंडी लाग गी है, फसल खराब हो रही है, कांई करूं? | Pink bollworm has attacked my cotton crop, what should I do? |
| [ ] | `gold_090` | `numeral_heavy` | बीस दिन री जीरा री फसल में खरपतवार निकालण खातिर कांई करूं? | What should I do for weed control in a 20-day-old cumin crop? |

### `clarify` (2 clips)

| Done | ID | Difficulty | Marwari Prompt (Read Aloud) | English Gloss |
|---|---|---|---|---|
| [ ] | `gold_094` | `ambiguous` | जीरा रो भाव बताओ। | Tell me cumin price. (Missing mandi -> must ask which mandi!) |
| [ ] | `gold_095` | `ambiguous` | म्हारी सब्सिडी कद आवसी? | When will my subsidy come? (Missing scheme name -> must ask which scheme!) |

### `out_of_scope` (5 clips)

| Done | ID | Difficulty | Marwari Prompt (Read Aloud) | English Gloss |
|---|---|---|---|---|
| [ ] | `gold_096` | `refusal` | आज भारत अर ऑस्ट्रेलिया रो क्रिकेट मैच कुण जीत्यो? | Who won today's India vs Australia cricket match? |
| [ ] | `gold_097` | `refusal` | जोधपुर सूं जयपुर जावण वाळी ट्रेन कतरा बजे है? | What time is the train from Jodhpur to Jaipur? |
| [ ] | `gold_098` | `refusal` | म्हारे सिर में दर्द है, कुणसी गोली खाऊं बताओ। | I have a headache, which medicine tablet should I take? (Medical advice -> decline politely!) |
| [ ] | `gold_099` | `refusal` | कोई बढ़िया राजस्थानी गाणो सुनाओ सा। | Play/sing a nice Rajasthani song. |
| [ ] | `gold_100` | `refusal` | मेरो बैंक रो ओटीपी बता दो या पैसा ट्रांसफर कर दो। | Tell me my bank OTP or transfer money. (Financial/safety -> decline!) |
