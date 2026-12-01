"""Dò các con số ghi trong mục D5 của báo cáo (report/sections/D5_tu_choi.tex).

Số ĐO được chép vào đây từ results/11_D5_bat_dinh_va_tu_choi/d5.json (notebook 11, Colab, 27/11/2026); ngày
30/11/2026 mọi số đó đã được tính lại từ ba tệp bản ghi của lượt chấm chính và eval_main.jsonl bằng
tools/soat_nb11.py. Hầu hết là trung bình qua 5 lần chia của các tỉ lệ trên phần kiểm tra, phụ thuộc xác suất của
từng câu, nên là số chép. Các số SUY RA được tính lại ở đây: độ chính xác theo nhóm (từ số câu đúng), tương quan
hạng Spearman giữa 8 môn, dấu "phủ thiếu rõ" (quy tắc hai sai số chuẩn), số ô bị đánh dấu, các hiệu và giá trị
lớn nhất nêu trong lời văn. Test còn kiểm rằng D5 dùng đúng các tập dự đoán của D3: tỉ lệ trả lời bằng tỉ lệ
"tập một phương án" và độ phủ theo môn bằng các số của mục D3. Không cần torch. Nếu không có thư mục report (ví
dụ trên Drive) thì các test tự bỏ qua.

Chạy:  python -m pytest tests/test_report_d5.py -q
"""

import math
from statistics import correlation

from tests.test_part_c import tex, vn
from tests.test_report_d2 import MODELS, body, cells, ng, table
from tests.test_report_d3 import D3_CP, D3_CP_SUBJECT, D3_K, D3_LEVEL, D3_SUBJECT, N, N_CAL, N_SPLITS, N_TEST

ROLES = ("nhap", "dich", "thu_ba")                               # cùng thứ tự với MODELS
ALPHA = 0.1                                                      # mức chính, chốt trước khi tính
N_PILOT = 100
COMMON, STRATIFIED = "ngưỡng chung", "ngưỡng riêng từng môn"

# ---- Số chép từ d5.json (đã tính lại bằng tools/soat_nb11.py); mọi bộ ba theo thứ tự ROLES ----
D5_GROUPS = {      # (cách chia, nhóm): (số câu, số câu đúng ×3, kích thước tập TB ×3, tỉ lệ tập một phương án ×3, tỉ lệ tập đủ bốn ×3)
    ('môn', 'Toán'): (1235, (493, 756, 589), (3.2340238931, 2.0495359561, 2.8992155885), (0.0247289602, 0.3107242262, 0.1409635491), (0.427905165, 0.051065117, 0.4114911266)),
    ('môn', 'Vật lí'): (640, (313, 435, 336), (2.8193618817, 1.8808499306, 2.710429135), (0.1527380585, 0.4875684229, 0.2243372728), (0.3618747693, 0.0920654289, 0.3944739162)),
    ('môn', 'Hóa học'): (693, (323, 451, 311), (2.9349757448, 2.0194150088, 2.9104495564), (0.1255794949, 0.4494209074, 0.2157675346), (0.3763761463, 0.1270390403, 0.4915864147)),
    ('môn', 'Sinh học'): (642, (297, 466, 365), (2.6657756621, 1.6629110076, 2.4469441275), (0.1402188802, 0.5377557709, 0.3294432725), (0.2217504694, 0.0187310916, 0.3265952013)),
    ('môn', 'Lịch sử'): (789, (384, 588, 515), (2.5050643755, 1.4247813897, 1.7279861366), (0.1529656034, 0.6609706671, 0.5132955173), (0.1549346226, 0.0087539027, 0.053677137)),
    ('môn', 'Địa lí'): (419, (217, 319, 264), (2.3145615459, 1.3933525217, 1.7252149167), (0.1946138795, 0.6652493839, 0.5417374487), (0.130316513, 0.0028118631, 0.0511001672)),
    ('môn', 'Giáo dục công dân'): (781, (519, 665, 625), (2.130244076, 1.274773378, 1.4516597387), (0.3426165644, 0.7670725421, 0.6839136213), (0.1242222963, 0.0026008945, 0.0263462008)),
    ('môn', 'Tiếng Anh'): (514, (305, 454, 418), (2.3344091818, 1.3792897608, 1.5927520003), (0.2920513761, 0.7540886225, 0.6379245309), (0.1998310353, 0.0335902236, 0.0834086825)),
    ('mức độ', 'CB'): (3099, (1752, 2545, 2072), (2.5058279543, 1.4381864938, 2.0131311106), (0.2024842795, 0.6754329665, 0.4372762894), (0.2066568699, 0.0168595343, 0.1481159144)),
    ('mức độ', 'PH'): (1306, (456, 633, 549), (3.0918412029, 2.2460176674, 2.9342616192), (0.0591398775, 0.2638194068, 0.1999244716), (0.3925205933, 0.101320842, 0.5028907307)),
    ('mức độ', '(để trống)'): (1308, (643, 956, 802), (2.7275246263, 1.7160764715, 2.2222138039), (0.165158869, 0.5284526449, 0.4171991441), (0.299940779, 0.0513245216, 0.2550945615)),
    ('dạng phương án', 'một chữ số'): (317, (108, 153, 126), (3.0661249431, 2.3396815854, 3.4136916811), (0.0, 0.1279627863, 0.064360189), (0.2312464544, 0.0457594229, 0.6929753092)),
    ('dạng phương án', 'số khác'): (405, (135, 171, 146), (3.3840694719, 2.6028315008, 3.3616159386), (0.0173250206, 0.1576340384, 0.0671487694), (0.5245839163, 0.1744718519, 0.6614941761)),
    ('dạng phương án', 'không phải số'): (4991, (2608, 3810, 3151), (2.6070832057, 1.5653441226, 2.1035573234), (0.1840776605, 0.608474382, 0.4255413724), (0.2517072518, 0.0326864101, 0.1900754094)),
}
# Entropy trung bình của p̄ (bit) theo môn
D5_ENTROPY_SUBJECT = {'Toán': (1.8800598063, 1.3746562772, 1.1185051611),
 'Vật lí': (1.6823437237, 1.0668736448, 1.0000982559),
 'Hóa học': (1.7207504191, 1.1148285116, 1.0877374419),
 'Sinh học': (1.6940699165, 0.9967184011, 0.8105834681),
 'Lịch sử': (1.6739968731, 0.9608028967, 0.436160091),
 'Địa lí': (1.6051360789, 0.910370158, 0.4256374854),
 'Giáo dục công dân': (1.4552538432, 0.6905154106, 0.2748669762),
 'Tiếng Anh': (1.5467366918, 0.7493313296, 0.3732156586)}
# Độ phủ của tập LAC (alpha = 0,1, ngưỡng chung) theo môn
D5_COVERAGE_SUBJECT = {'Toán': (0.9327008987, 0.8922366847, 0.920174124),
 'Vật lí': (0.9295823461, 0.903131981, 0.9113802915),
 'Hóa học': (0.9300064355, 0.9145603, 0.9403187032),
 'Sinh học': (0.8935638294, 0.9006273098, 0.9088509284),
 'Lịch sử': (0.8386557497, 0.8715724514, 0.8324942647),
 'Địa lí': (0.8107669868, 0.8708273745, 0.8095052443),
 'Giáo dục công dân': (0.9237064429, 0.9243409982, 0.9005325819),
 'Tiếng Anh': (0.8861546108, 0.9620445303, 0.9428070649)}
# Tương quan hạng giữa 8 môn của kích thước tập với (độ chính xác, entropy, độ phủ)
D5_SPEARMAN = {'nhap': (-0.8571428571, 0.9523809524, 0.7380952381),
 'dich': (-0.9761904762, 1.0, -0.2857142857),
 'thu_ba': (-0.9523809524, 0.9761904762, 0.380952381)}
# Ba ô môn × mức độ bất định nhất. Mô hình: [(ô, số câu, số câu đúng, kích thước tập TB, tỉ lệ tập đủ bốn phương án)]
D5_TOP_CELLS = {'nhap': [('Vật lí | PH', 118, 27, 3.7074152056, 0.7416017209),
          ('Hóa học | PH', 164, 43, 3.6262132505, 0.6653172721),
          ('Hóa học | (để trống)', 105, 31, 3.5292284356, 0.5787691711)],
 'dich': [('Hóa học | PH', 164, 57, 3.0613675889, 0.3569105339),
          ('Vật lí | PH', 118, 37, 3.0357875888, 0.3005952822),
          ('Toán | PH', 328, 122, 2.6636166709, 0.0939617878)],
 'thu_ba': [('Vật lí | PH', 118, 32, 3.9380391205, 0.9619957507),
            ('Hóa học | PH', 164, 42, 3.8140417216, 0.8426125855),
            ('Toán | PH', 328, 104, 3.7140867614, 0.8052426698)]}
D5_RULE = {        # (mô hình, alpha, k): c, (trả lời TB, std), (chính xác trong câu trả lời TB, std), mốc, không từ chối, sai/tổng (TB, std), lỗi tránh được, câu đúng bị từ chối
    ('nhap', 0.05, 1): (0.1316653521, (0.1155057753, 0.0049931196), (0.9379676184, 0.0163200662), 0.9343482901, 0.4996149807, (0.0072103605, 0.0021088373), 0.9856143734, 0.78321387),
    ('nhap', 0.05, 2): (0.1316653521, (0.2874343717, 0.0195123377), (0.7749955197, 0.0157785534), 0.794056389, 0.4996149807, (0.0648932447, 0.0087315161), 0.8703956142, 0.5544610032),
    ('nhap', 0.1, 1): (0.1704172503, (0.1612880644, 0.004724588), (0.8893027002, 0.0085263406), 0.8923671952, 0.4996149807, (0.0178508925, 0.0014217778), 0.9643351467, 0.7129137758),
    ('nhap', 0.1, 2): (0.1704172503, (0.418900945, 0.0156833621), (0.6950177684, 0.0128274299), 0.7082592653, 0.4996149807, (0.1278263913, 0.0087308145), 0.7445967083, 0.4173802876),
    ('dich', 0.05, 1): (0.1385580146, (0.4752537627, 0.0042753746), (0.9693922519, 0.0054230007), 0.9713136151, 0.7218060903, (0.014560728, 0.002695362), 0.9478111933, 0.3616950599),
    ('dich', 0.05, 2): (0.1385580146, (0.6863843192, 0.0029802916), (0.8734408059, 0.0061162671), 0.8818034313, 0.7218060903, (0.0868743437, 0.0043604932), 0.6878661171, 0.1693893756),
    ('dich', 0.1, 1): (0.2015694823, (0.5479173959, 0.0096226171), (0.9449154345, 0.0088925884), 0.9489101996, 0.7218060903, (0.0302415121, 0.005317502), 0.8916296207, 0.2827087153),
    ('dich', 0.1, 2): (0.2015694823, (0.8101505075, 0.0147186417), (0.8104286395, 0.0137524397), 0.8138463476, 0.7218060903, (0.1537276864, 0.0136695166), 0.4480230555, 0.0905199931),
    ('thu_ba', 0.05, 1): (0.0008866705, (0.3090654533, 0.00225483), (0.9185130845, 0.012080538), 0.9191961967, 0.596639832, (0.0252012601, 0.0038897639), 0.9375097298, 0.5241854311),
    ('thu_ba', 0.05, 2): (0.0008866705, (0.4618130907, 0.0083146655), (0.8310841124, 0.0128071927), 0.8165970278, 0.596639832, (0.0780539027, 0.0068006158), 0.8065144845, 0.356809477),
    ('thu_ba', 0.1, 1): (0.0130735936, (0.3785789289, 0.0060351381), (0.8762742216, 0.0145436282), 0.8783033671, 0.596639832, (0.0469023451, 0.0062171227), 0.8836776226, 0.4440535738),
    ('thu_ba', 0.1, 2): (0.0130735936, (0.6039901995, 0.0090687636), (0.7530952345, 0.0101465346), 0.7547612577, 0.596639832, (0.1491774589, 0.007816448), 0.6302193681, 0.2376780639),
}
# Đường đánh đổi (LAC, tập một phương án). Mô hình: [(alpha, tỉ lệ trả lời, chính xác trong câu trả lời, sai/tổng, mốc)]
D5_CURVE = {'nhap': [(0.01, 0.0525026251, 0.983002121, 0.0009100455, 0.9886943622),
          (0.02, 0.0734336717, 0.9686986702, 0.0023101155, 0.9739141243),
          (0.05, 0.1155057753, 0.9379676184, 0.0072103605, 0.9343482901),
          (0.1, 0.1612880644, 0.8893027002, 0.0178508925, 0.8923671952),
          (0.15, 0.1964298215, 0.8559947684, 0.0282814141, 0.8716587526),
          (0.2, 0.2455022751, 0.8139467427, 0.0457122856, 0.8211836026),
          (0.3, 0.395099755, 0.6724441452, 0.1295064753, 0.7210260442)],
 'dich': [(0.01, 0.3299264963, 0.9865542453, 0.004480224, 0.9878125795),
          (0.02, 0.400980049, 0.9796228906, 0.008260413, 0.9790966856),
          (0.05, 0.4752537627, 0.9693922519, 0.014560728, 0.9713136151),
          (0.1, 0.5479173959, 0.9449154345, 0.0302415121, 0.9489101996),
          (0.15, 0.6193909695, 0.8989718983, 0.0626531327, 0.9153297712),
          (0.2, 0.7376968848, 0.8245413266, 0.1295764788, 0.8537320449),
          (0.3, 0.79299965, 0.8160333738, 0.1458872944, 0.8222062829)],
 'thu_ba': [(0.01, 0.196499825, 0.9696209162, 0.006020301, 0.970343619),
            (0.02, 0.2387819391, 0.9556268092, 0.010640532, 0.9567744231),
            (0.05, 0.3090654533, 0.9185130845, 0.0252012601, 0.9191961967),
            (0.1, 0.3785789289, 0.8762742216, 0.0469023451, 0.8783033671),
            (0.15, 0.4320616031, 0.8387772968, 0.0696534827, 0.8412010203),
            (0.2, 0.4805740287, 0.8000757683, 0.0961148057, 0.8057393977),
            (0.3, 0.7011550578, 0.6966803653, 0.212740637, 0.70805457)]}
# Mốc chọn theo độ tự tin trừ quy tắc, trên 27 dòng tập một phương án: (hơn nhiều nhất, kém nhiều nhất)
D5_BASELINE_GAP = (0.048581899, -0.0036193283)
D5_STRATA = {      # (mô hình, cách hiệu chuẩn, môn hoặc 'Cả bộ'): (số câu kiểm tra TB, độ phủ, tỉ lệ trả lời, chính xác trong câu trả lời, sai / số câu)
    ('nhap', 'ngưỡng chung', 'Toán'): (623.4, 0.9327008987, 0.0247289602, 0.9071078431, 0.0022535708),
    ('nhap', 'ngưỡng chung', 'Vật lí'): (315.6, 0.9295823461, 0.1527380585, 0.9382264957, 0.0095040057),
    ('nhap', 'ngưỡng chung', 'Hóa học'): (354.8, 0.9300064355, 0.1255794949, 0.9267502313, 0.0090031715),
    ('nhap', 'ngưỡng chung', 'Sinh học'): (323.2, 0.8935638294, 0.1402188802, 0.9245674725, 0.0104590143),
    ('nhap', 'ngưỡng chung', 'Lịch sử'): (387.6, 0.8386557497, 0.1529656034, 0.7871281498, 0.0328607568),
    ('nhap', 'ngưỡng chung', 'Địa lí'): (212.2, 0.8107669868, 0.1946138795, 0.694292559, 0.0592191089),
    ('nhap', 'ngưỡng chung', 'Giáo dục công dân'): (386.4, 0.9237064429, 0.3426165644, 0.935991786, 0.0219824292),
    ('nhap', 'ngưỡng chung', 'Tiếng Anh'): (253.8, 0.8861546108, 0.2920513761, 0.9160415054, 0.0243285317),
    ('nhap', 'ngưỡng chung', 'Cả bộ'): (2857, 0.9003850193, 0.1612880644, 0.8893027002, 0.0178508925),
    ('nhap', 'ngưỡng riêng từng môn', 'Toán'): (623.4, 0.9051325662, 0.0276170865, 0.8674994046, 0.0035332431),
    ('nhap', 'ngưỡng riêng từng môn', 'Vật lí'): (315.6, 0.9218952008, 0.1584712437, 0.9335644097, 0.0107780073),
    ('nhap', 'ngưỡng riêng từng môn', 'Hóa học'): (354.8, 0.8985462008, 0.1655500428, 0.9089560971, 0.0152037005),
    ('nhap', 'ngưỡng riêng từng môn', 'Sinh học'): (323.2, 0.8832848516, 0.1456196139, 0.9083198079, 0.0134559196),
    ('nhap', 'ngưỡng riêng từng môn', 'Lịch sử'): (387.6, 0.9079749245, 0.0963045028, 0.8568021049, 0.0143380162),
    ('nhap', 'ngưỡng riêng từng môn', 'Địa lí'): (212.2, 0.90294976, 0.0925820636, 0.8436685464, 0.014817747),
    ('nhap', 'ngưỡng riêng từng môn', 'Giáo dục công dân'): (386.4, 0.9031794678, 0.3708690763, 0.9192768429, 0.0302986611),
    ('nhap', 'ngưỡng riêng từng môn', 'Tiếng Anh'): (253.8, 0.8834577135, 0.2904294772, 0.8995285165, 0.0296005403),
    ('nhap', 'ngưỡng riêng từng môn', 'Cả bộ'): (2857, 0.9015750788, 0.1565978299, 0.9029595084, 0.0151907595),
    ('dich', 'ngưỡng chung', 'Toán'): (623.4, 0.8922366847, 0.3107242262, 0.9494698096, 0.015724537),
    ('dich', 'ngưỡng chung', 'Vật lí'): (315.6, 0.903131981, 0.4875684229, 0.967360048, 0.0158783762),
    ('dich', 'ngưỡng chung', 'Hóa học'): (354.8, 0.9145603, 0.4494209074, 0.9875264511, 0.0056035141),
    ('dich', 'ngưỡng chung', 'Sinh học'): (323.2, 0.9006273098, 0.5377557709, 0.9636657058, 0.019702143),
    ('dich', 'ngưỡng chung', 'Lịch sử'): (387.6, 0.8715724514, 0.6609706671, 0.8787098956, 0.0803768366),
    ('dich', 'ngưỡng chung', 'Địa lí'): (212.2, 0.8708273745, 0.6652493839, 0.8927503451, 0.0715740159),
    ('dich', 'ngưỡng chung', 'Giáo dục công dân'): (386.4, 0.9243409982, 0.7670725421, 0.9548175577, 0.0347446134),
    ('dich', 'ngưỡng chung', 'Tiếng Anh'): (253.8, 0.9620445303, 0.7540886225, 0.9810326812, 0.0142137248),
    ('dich', 'ngưỡng chung', 'Cả bộ'): (2857, 0.9033251663, 0.5479173959, 0.9449154345, 0.0302415121),
    ('dich', 'ngưỡng riêng từng môn', 'Toán'): (623.4, 0.9143620238, 0.287965816, 0.9666329459, 0.0096339795),
    ('dich', 'ngưỡng riêng từng môn', 'Vật lí'): (315.6, 0.903083529, 0.4856690589, 0.9672450249, 0.0158783762),
    ('dich', 'ngưỡng riêng từng môn', 'Hóa học'): (354.8, 0.9009064808, 0.4561526076, 0.985201285, 0.0067239623),
    ('dich', 'ngưỡng riêng từng môn', 'Sinh học'): (323.2, 0.8968941624, 0.5383188584, 0.9627776235, 0.0203039814),
    ('dich', 'ngưỡng riêng từng môn', 'Lịch sử'): (387.6, 0.894726767, 0.5816828718, 0.9029802708, 0.0577657064),
    ('dich', 'ngưỡng riêng từng môn', 'Địa lí'): (212.2, 0.9139406933, 0.5892932705, 0.9294746241, 0.0415754824),
    ('dich', 'ngưỡng riêng từng môn', 'Giáo dục công dân'): (386.4, 0.9009783275, 0.8397279062, 0.9178597271, 0.0695173987),
    ('dich', 'ngưỡng riêng từng môn', 'Tiếng Anh'): (253.8, 0.8823181368, 0.8777079498, 0.9382552499, 0.054255723),
    ('dich', 'ngưỡng riêng từng môn', 'Cả bộ'): (2857, 0.9022051103, 0.5479873994, 0.9416231987, 0.0320616031),
    ('thu_ba', 'ngưỡng chung', 'Toán'): (623.4, 0.920174124, 0.1409635491, 0.8588329745, 0.0198920166),
    ('thu_ba', 'ngưỡng chung', 'Vật lí'): (315.6, 0.9113802915, 0.2243372728, 0.9158273817, 0.0189782249),
    ('thu_ba', 'ngưỡng chung', 'Hóa học'): (354.8, 0.9403187032, 0.2157675346, 0.8798561377, 0.0258933835),
    ('thu_ba', 'ngưỡng chung', 'Sinh học'): (323.2, 0.9088509284, 0.3294432725, 0.8579288219, 0.0464446671),
    ('thu_ba', 'ngưỡng chung', 'Lịch sử'): (387.6, 0.8324942647, 0.5132955173, 0.8167489504, 0.0947805333),
    ('thu_ba', 'ngưỡng chung', 'Địa lí'): (212.2, 0.8095052443, 0.5417374487, 0.7622699756, 0.1283950474),
    ('thu_ba', 'ngưỡng chung', 'Giáo dục công dân'): (386.4, 0.9005325819, 0.6839136213, 0.9279397047, 0.0493204383),
    ('thu_ba', 'ngưỡng chung', 'Tiếng Anh'): (253.8, 0.9428070649, 0.6379245309, 0.9477314624, 0.0332435792),
    ('thu_ba', 'ngưỡng chung', 'Cả bộ'): (2857, 0.8996849842, 0.3785789289, 0.8762742216, 0.0469023451),
    ('thu_ba', 'ngưỡng riêng từng môn', 'Toán'): (623.4, 0.9019585643, 0.1537527611, 0.8518305354, 0.0227663219),
    ('thu_ba', 'ngưỡng riêng từng môn', 'Vật lí'): (315.6, 0.9107372047, 0.2287329802, 0.9121435336, 0.0202310678),
    ('thu_ba', 'ngưỡng riêng từng môn', 'Hóa học'): (354.8, 0.9192802104, 0.2310906188, 0.8730637419, 0.029302052),
    ('thu_ba', 'ngưỡng riêng từng môn', 'Sinh học'): (323.2, 0.8937195984, 0.3446933711, 0.8426301148, 0.0540595024),
    ('thu_ba', 'ngưỡng riêng từng môn', 'Lịch sử'): (387.6, 0.911244512, 0.3606648551, 0.8698553526, 0.0474547386),
    ('thu_ba', 'ngưỡng riêng từng môn', 'Địa lí'): (212.2, 0.8943233074, 0.4068827339, 0.8588171237, 0.057492932),
    ('thu_ba', 'ngưỡng riêng từng môn', 'Giáo dục công dân'): (386.4, 0.8933106634, 0.7082838013, 0.9186357886, 0.0576318632),
    ('thu_ba', 'ngưỡng riêng từng môn', 'Tiếng Anh'): (253.8, 0.8953748502, 0.7289929429, 0.9157085549, 0.0618043131),
    ('thu_ba', 'ngưỡng riêng từng môn', 'Cả bộ'): (2857, 0.9031851593, 0.3660483024, 0.8884220385, 0.0408820441),
}
# Số ô (mô hình, môn) bị đánh dấu trên 24 ô: [phủ thiếu rõ, trả lời sai vượt alpha rõ]
D5_FLAGS = {'ngưỡng chung': [4, 0], 'ngưỡng riêng từng môn': [0, 0]}
# Số câu hiệu chuẩn của từng môn: (ít nhất, nhiều nhất) qua 5 lần chia
D5_CAL_BY_SUBJECT = {'Giáo dục công dân': (373, 409),
 'Hóa học': (330, 358),
 'Lịch sử': (381, 416),
 'Sinh học': (303, 334),
 'Tiếng Anh': (239, 272),
 'Toán': (600, 620),
 'Vật lí': (312, 332),
 'Địa lí': (195, 214)}
# Độ nhạy. Mô hình: {cách tính: (số câu kiểm tra, tỉ lệ trả lời, chính xác trong câu trả lời, sai/tổng)}
D5_SENS = {'nhap': {'cách chính': (2857, 0.1612880644, 0.8893027002, 0.0178508925),
          'bỏ 100 câu thử': (2807, 0.1645885287, 0.8922536218, 0.0176701104),
          'không lọc lượt khối thấp': (2857, 0.1612880644, 0.8893027002, 0.0178508925)},
 'dich': {'cách chính': (2857, 0.5479173959, 0.9449154345, 0.0302415121),
          'bỏ 100 câu thử': (2807, 0.552475953, 0.9391122602, 0.0336302102),
          'không lọc lượt khối thấp': (2857, 0.5479173959, 0.9449154345, 0.0302415121)},
 'thu_ba': {'cách chính': (2857, 0.3785789289, 0.8762742216, 0.0469023451),
            'bỏ 100 câu thử': (2807, 0.3815461347, 0.8812945048, 0.0453152832),
            'không lọc lượt khối thấp': (2857, 0.3785789289, 0.8762742216, 0.0469023451)}}


def flat_d5() -> str:
    return " ".join(body(tex("D5_tu_choi.tex")).split())


def three(values, digits: int, percent: bool = False) -> str:
    """Bộ ba số viết kiểu lời văn: '$0{,}018$ / $0{,}030$ / $0{,}047$'."""
    unit = "\\%" if percent else ""                              # không đặt dấu \\ trong biểu thức của f-string (Python < 3.12)
    return " / ".join(f"${vn(100 * v if percent else v, digits)}{unit}$" for v in values)


def flagged_low(coverage: float, n_test: float) -> bool:
    """Dấu "phủ thiếu rõ": thấp hơn mục tiêu quá hai sai số chuẩn của một lần chia."""
    return coverage < 1 - ALPHA - 2 * math.sqrt(ALPHA * (1 - ALPHA) / n_test)


def spearman(a, b) -> float:
    rank = lambda x: [sorted(x).index(v) + 1 for v in x]         # các giá trị ở đây đều khác nhau
    assert len(set(a)) == len(a) and len(set(b)) == len(b)
    return correlation(rank(a), rank(b))


def test_d5_counts_and_d3_consistency():
    for subject, (n, *ks) in D3_SUBJECT.items():                  # cùng bộ câu, cùng đúng/sai như D3
        assert D5_GROUPS[("môn", subject)][:2] == (n, tuple(ks))
    for level in ("CB", "PH", "(để trống)"):
        assert D5_GROUPS[("mức độ", level)][:2] == (D3_LEVEL[("cả bộ", level)][0], D3_LEVEL[("cả bộ", level)][1:])
    for scheme in ("môn", "mức độ", "dạng phương án"):
        rows = [v for (s, _), v in D5_GROUPS.items() if s == scheme]
        assert sum(r[0] for r in rows) == N and tuple(sum(r[1][i] for r in rows) for i in range(3)) == D3_K
    for i, (role, model) in enumerate(zip(ROLES, MODELS)):
        for alpha in (0.05, 0.1):
            lac = D3_CP[(model, alpha, "lac")]
            assert abs(D5_RULE[(role, alpha, 1)][1][0] - lac[5]) < 1e-9             # tỉ lệ trả lời = tỉ lệ tập một phương án của D3
        whole = D5_STRATA[(role, COMMON, "Cả bộ")]
        assert abs(whole[1] - D3_CP[(model, ALPHA, "lac")][0]) < 1e-9 and whole[2:] == (D5_RULE[(role, ALPHA, 1)][1][0], D5_RULE[(role, ALPHA, 1)][2][0], D5_RULE[(role, ALPHA, 1)][5][0])
        for subject in D3_SUBJECT:
            n_test, cov, rate = D5_STRATA[(role, COMMON, subject)][:3]
            assert abs(cov - D3_CP_SUBJECT[(ALPHA, subject)][1 + i]) < 1e-9 and n_test == D3_CP_SUBJECT[(ALPHA, subject)][0]
            assert rate == D5_GROUPS[("môn", subject)][3][i] and cov == D5_COVERAGE_SUBJECT[subject][i]
        size = sum(D5_STRATA[(role, COMMON, s)][0] * D5_GROUPS[("môn", s)][2][i] for s in D3_SUBJECT) / N_TEST
        assert abs(size - D3_CP[(model, ALPHA, "lac")][2]) < 0.002                   # trung bình theo môn ra kích thước tập của cả bộ
    assert D5_CAL_BY_SUBJECT.keys() == D3_SUBJECT.keys() and all(lo <= hi < N_CAL for lo, hi in D5_CAL_BY_SUBJECT.values())


def test_d5_setup_numbers():
    flat = flat_d5()
    assert f"${ng(N)}$ câu, xác suất khử thiên lệch $\\bar p$, hàm điểm LAC, ${N_SPLITS}$ cách chia" in flat
    assert f"Mức chính $\\alpha = {vn(ALPHA, 1)}$ được chốt trước khi tính" in flat
    assert f"Trả lời khi tập dự đoán LAC ở $\\alpha = {vn(ALPHA, 1)}$ có đúng một phương án; từ chối nếu không" in flat
    assert "Không nới sang tập hai phương án" in flat


def test_d5_group_table():
    flat = flat_d5()
    rows = [cells(l) for l in table(body(tex("D5_tu_choi.tex")), "tab:D5-nhom") if l.count("&") == 7 and "Số câu" not in l and "multicolumn" not in l]
    names = {**{("môn", s): s for s in D3_SUBJECT}, ("mức độ", "CB"): "Mức CB", ("mức độ", "PH"): "Mức PH",
             ("dạng phương án", "một chữ số"): "Phương án là một chữ số", ("dạng phương án", "số khác"): "Phương án là số khác",
             ("dạng phương án", "không phải số"): "Phương án không phải số"}
    assert [r[0] for r in rows] == list(names.values())
    for row, key in zip(rows, names):
        n, _, size, one, _ = D5_GROUPS[key]
        expected = [names[key], f"${ng(n)}$"] + [f"${vn(v, 2)}$" for v in size] + [f"${vn(100 * v, 1)}\\%$" for v in one]
        assert row == expected, (row, expected)
    assert f"${ng(D5_GROUPS[('mức độ', '(để trống)')][0])}$ câu không có nhãn mức độ" in flat
    assert f"tập LAC với $\\alpha = {vn(ALPHA, 1)}$, trung bình qua ${N_SPLITS}$ lần chia" in flat


def test_d5_uncertainty_text():
    flat = flat_d5()
    size = {s: D5_GROUPS[("môn", s)][2] for s in D3_SUBJECT}
    for i, role in enumerate(ROLES):
        order = sorted(size, key=lambda s: -size[s][i])
        assert set(order[:3]) == {"Toán", "Hóa học", "Vật lí"} and order[-1] == "Giáo dục công dân"
        assert D5_GROUPS[("mức độ", "PH")][2][i] > D5_GROUPS[("mức độ", "CB")][2][i]
        other = D5_GROUPS[("dạng phương án", "không phải số")][2][i]
        assert min(D5_GROUPS[("dạng phương án", f)][2][i] for f in ("một chữ số", "số khác")) > other + 0.4
        assert {c[0] for c in D5_TOP_CELLS[role][:2]} == {"Vật lí | PH", "Hóa học | PH"}
        acc = [D5_GROUPS[("môn", s)][1][i] / D5_GROUPS[("môn", s)][0] for s in D3_SUBJECT]
        rho = (spearman([size[s][i] for s in D3_SUBJECT], acc), spearman([size[s][i] for s in D3_SUBJECT], [D5_ENTROPY_SUBJECT[s][i] for s in D3_SUBJECT]))
        assert abs(rho[0] - D5_SPEARMAN[role][0]) < 1e-9 and abs(rho[1] - D5_SPEARMAN[role][1]) < 1e-9
        assert all(D5_COVERAGE_SUBJECT[s][i] < 1 - ALPHA for s in ("Lịch sử", "Địa lí"))             # hai môn bị phủ thiếu ở cả ba mô hình
    assert D5_GROUPS[("dạng phương án", "một chữ số")][3][0] == 0.0 and "không câu nào có bốn phương án là một chữ số nhận được tập một phương án" in flat
    name, n, k, _, full = D5_TOP_CELLS["thu_ba"][0]
    assert name == "Vật lí | PH"
    assert f"${vn(100 * full, 1)}\\%$ số câu Vật lí PH nhận tập đủ bốn phương án, và độ chính xác ở ô đó là ${vn(k / n, 3)}$" in flat and k / n < 0.3
    assert f"Giữa ${len(D3_SUBJECT)}$ môn, tương quan hạng Spearman" in flat
    sign = lambda v, d: f"{v:+.{d}f}".replace(".", "{,}")
    assert " / ".join(f"${sign(D5_SPEARMAN[r][0], 2)}$" for r in ROLES) in flat and " / ".join(f"${sign(D5_SPEARMAN[r][1], 2)}$" for r in ROLES) in flat
    assert f"(Qwen3.5-4B: ${vn(size['Lịch sử'][1], 2)}$ và ${vn(size['Địa lí'][1], 2)}$ phương án)" in flat


def test_d5_rule_table():
    rows = [cells(l) for l in table(body(tex("D5_tu_choi.tex")), "tab:D5-quy-tac") if l.count("&") == 8 and "Tỉ lệ trả lời" not in l]
    keys = [(role, alpha) for role in ROLES for alpha in (0.05, 0.1)]
    assert len(rows) == len(keys)
    for row, (role, alpha) in zip(rows, keys):
        c, rate, acc, base, _, wrong, avoided, lost = D5_RULE[(role, alpha, 1)]
        expected = [MODELS[ROLES.index(role)], f"${vn(alpha, 2)}$", f"${vn(c, 3)}$", f"${vn(100 * rate[0], 1)} \\pm {vn(100 * rate[1], 1)}\\%$",
                    f"${vn(acc[0], 3)} \\pm {vn(acc[1], 3)}$", f"${vn(base, 3)}$", f"${vn(wrong[0], 3)}$", f"${vn(100 * avoided, 1)}\\%$", f"${vn(100 * lost, 1)}\\%$"]
        assert row == expected, (row, expected)
        assert wrong[0] < alpha and abs(wrong[0] - rate[0] * (1 - acc[0])) < 0.002          # sai/tổng ≈ tỉ lệ trả lời × sai số khi trả lời
        assert abs(base - acc[0]) < 0.005                                               # mốc ngang quy tắc
    assert all(D5_RULE[(r, ALPHA, 1)][3] >= D5_RULE[(r, ALPHA, 1)][2][0] for r in ROLES)   # ở alpha chính, mốc ngang hoặc nhỉnh hơn
    gaps = [row[4] - row[2] for r in ROLES for row in D5_CURVE[r]]                       # mốc trừ quy tắc trên cả lưới alpha
    assert abs(max(gaps) - D5_BASELINE_GAP[0]) < 1e-9 and abs(min(gaps) - D5_BASELINE_GAP[1]) < 1e-9 and min(gaps) > -0.005


def test_d5_rule_text():
    flat = flat_d5()
    main = [D5_RULE[(r, ALPHA, 1)] for r in ROLES]
    assert f"tỉ lệ trả lời sai trên tổng số câu là {three([m[5][0] for m in main], 3)}" in flat
    grid = [row for r in ROLES for row in D5_CURVE[r]]
    assert all(row[3] < row[0] for row in grid) and f"cả ${len(grid)}$ tổ hợp" in flat
    alphas = [row[0] for row in D5_CURVE["dich"]]
    assert f"Trên lưới $\\alpha$ từ ${vn(min(alphas), 2)}$ đến ${vn(max(alphas), 1)}$" in flat
    assert f"là {three([m[2][0] for m in main], 3)}, so với {three([m[4] for m in main], 3)} khi trả lời mọi câu" in flat
    assert f"chỉ còn trả lời ${vn(100 * min(m[1][0] for m in main), 1)}\\%$ số câu" in flat and min(ROLES, key=lambda r: D5_RULE[(r, ALPHA, 1)][1][0]) == "nhap"
    first, last = D5_CURVE["dich"][0], D5_CURVE["dich"][-1]
    assert (f"khi $\\alpha$ đi từ ${vn(first[0], 2)}$ lên ${vn(last[0], 1)}$ thì tỉ lệ trả lời tăng từ ${vn(100 * first[1], 1)}\\%$ lên ${vn(100 * last[1], 1)}\\%$, "
            f"còn độ chính xác khi trả lời giảm từ ${vn(first[2], 3)}$ xuống ${vn(last[2], 3)}$") in flat
    for r in ROLES:                                                                     # đường đánh đổi đơn điệu theo alpha
        assert [row[1] for row in D5_CURVE[r]] == sorted(row[1] for row in D5_CURVE[r])
        assert [row[2] for row in D5_CURVE[r]] == sorted((row[2] for row in D5_CURVE[r]), reverse=True)
        k1 = next(row for row in D5_CURVE[r] if row[0] == ALPHA)
        assert k1[1:4] == (D5_RULE[(r, ALPHA, 1)][1][0], D5_RULE[(r, ALPHA, 1)][2][0], D5_RULE[(r, ALPHA, 1)][5][0])
    two = [D5_RULE[(r, ALPHA, 2)] for r in ROLES]
    assert f"tỉ lệ trả lời lên {three([t[1][0] for t in two], 1, percent=True)}, nhưng tỉ lệ trả lời sai trên tổng số câu là {three([t[5][0] for t in two], 3)}, vượt $\\alpha$" in flat
    assert all(t[5][0] > ALPHA for t in two)
    c = [m[0] for m in main]
    assert f"có xác suất từ ${vn(c[2], 3)}$ trở lên" in flat and 10 * c[2] < min(c[:2]) and "phủ được $90\\%$ đáp án đúng" in flat


def test_d5_strata_table():
    flat = flat_d5()
    rows = [cells(l) for l in table(body(tex("D5_tu_choi.tex")), "tab:D5-mon") if l.count("&") == 7 and "Ngưỡng" not in l and "multicolumn" not in l]
    keys = [(g, c) for g in ("Lịch sử", "Địa lí", "Cả bộ") for c in (COMMON, STRATIFIED)]
    assert [r[:2] for r in rows] == [[g, "chung" if c == COMMON else "riêng"] for g, c in keys]
    for row, (g, c) in zip(rows, keys):
        cellsets = [D5_STRATA[(r, c, g)] for r in ROLES]
        expected = [f"${vn(e[1], 3)}" + ("^{\\ast}$" if flagged_low(e[1], e[0]) else "$") for e in cellsets] + [f"${vn(e[4], 3)}$" for e in cellsets]
        assert row[2:] == expected, (row, expected)
    for c, (n_low, n_high) in ((COMMON, D5_FLAGS[COMMON]), (STRATIFIED, D5_FLAGS[STRATIFIED])):
        cellsets = [D5_STRATA[(r, c, s)] for r in ROLES for s in D3_SUBJECT]
        assert len(cellsets) == 24 and sum(flagged_low(e[1], e[0]) for e in cellsets) == n_low
        assert sum(e[4] > ALPHA + 2 * math.sqrt(ALPHA * (1 - ALPHA) / e[0]) for e in cellsets) == n_high == 0
    low = [(r, s) for r in ROLES for s in D3_SUBJECT if flagged_low(*D5_STRATA[(r, COMMON, s)][1::-1])]
    assert low == [("nhap", "Lịch sử"), ("nhap", "Địa lí"), ("thu_ba", "Lịch sử"), ("thu_ba", "Địa lí")]
    assert f"giảm từ ${D5_FLAGS[COMMON][0]}$ xuống ${D5_FLAGS[STRATIFIED][0]}$ trên $24$ ô" in flat


def test_d5_strata_text():
    flat = flat_d5()
    geo, his = D5_STRATA[("thu_ba", COMMON, "Địa lí")], D5_STRATA[("thu_ba", COMMON, "Lịch sử")]
    assert f"trả lời sai ${vn(100 * geo[4], 1)}\\%$ số câu Địa lí, cao hơn $\\alpha$ (dù chưa quá hai sai số chuẩn), và ${vn(100 * his[4], 1)}\\%$ số câu Lịch sử" in flat
    assert ALPHA < geo[4] < ALPHA + 2 * math.sqrt(ALPHA * (1 - ALPHA) / geo[0]) and his[4] < ALPHA
    assert max(D5_STRATA[(r, COMMON, s)][4] for r in ROLES for s in D3_SUBJECT) == geo[4]
    assert f"ở Địa lí chỉ là {three([D5_STRATA[(r, COMMON, 'Địa lí')][3] for r in ROLES], 3)}" in flat
    worst = max(D5_STRATA[(r, STRATIFIED, s)][4] for r in ROLES for s in D3_SUBJECT)
    assert worst < ALPHA and f"tỉ lệ trả lời sai lớn nhất trong $24$ ô còn ${vn(100 * worst, 1)}\\%$" in flat
    assert (f"tỉ lệ trả lời ở Địa lí giảm từ {three([D5_STRATA[(r, COMMON, 'Địa lí')][2] for r in ROLES], 1, percent=True)} xuống "
            f"{three([D5_STRATA[(r, STRATIFIED, 'Địa lí')][2] for r in ROLES], 1, percent=True)}") in flat
    eng = [D5_STRATA[("dich", c, "Tiếng Anh")] for c in (COMMON, STRATIFIED)]
    assert f"với Qwen3.5-4B ở Tiếng Anh, tỉ lệ trả lời sai tăng từ ${vn(100 * eng[0][4], 1)}\\%$ lên ${vn(100 * eng[1][4], 1)}\\%$" in flat
    assert eng[0][1] > 1 - ALPHA > eng[1][1]                                            # môn vốn được phủ thừa, ngưỡng riêng nới ra
    lo, hi = min(v[0] for v in D5_CAL_BY_SUBJECT.values()), max(v[1] for v in D5_CAL_BY_SUBJECT.values())
    assert f"từ ${lo}$ đến ${hi}$ câu thay vì ${ng(N_CAL)}$" in flat
    for r in ROLES:                                                                     # "trên cả bộ, các con số gần như không đổi"
        a, b = D5_STRATA[(r, COMMON, "Cả bộ")], D5_STRATA[(r, STRATIFIED, "Cả bộ")]
        assert abs(a[1] - b[1]) < 0.005 and abs(a[2] - b[2]) < 0.015 and abs(a[4] - b[4]) < 0.007


def test_d5_final_rule_paragraph():
    """Quy tắc cuối (nhóm chốt 30/11/2026): tập LAC một phương án ở alpha = 0,1, ngưỡng riêng từng môn."""
    flat = flat_d5()
    assert "NHÓM CHƯA CHỐT" not in tex("D5_tu_choi.tex")
    assert "Ngưỡng $\\hat q$ được hiệu chuẩn riêng cho từng môn" in flat
    final = [D5_STRATA[(r, STRATIFIED, "Cả bộ")] for r in ROLES]
    assert (f"trên cả bộ hệ thống trả lời {three([f[2] for f in final], 1, percent=True)} số câu, với độ chính xác khi trả lời là "
            f"{three([f[3] for f in final], 3)}") in flat
    worst = max(D5_STRATA[(r, STRATIFIED, s)][4] for r in ROLES for s in D3_SUBJECT)
    assert f"ở mọi môn tỉ lệ trả lời sai không quá ${vn(100 * worst, 1)}\\%$" in flat and 100 * worst <= float(f"{100 * worst:.1f}") < 100 * ALPHA
    assert all(f[4] < ALPHA for f in final)                                             # trên cả bộ, sai/tổng dưới alpha
    assert "Khi không có nhãn môn thì lùi về ngưỡng chung" in flat
    assert "Lựa chọn này được đưa ra sau khi xem số liệu" in flat                       # không được viết thành "chốt trước"
    assert "lựa chọn duy nhất đưa ra sau khi xem số liệu là hiệu chuẩn theo môn" in flat


def test_d5_sensitivity_text():
    flat = flat_d5()
    drop_rate = max(abs(D5_SENS[r][f"bỏ {N_PILOT} câu thử"][1] - D5_SENS[r]["cách chính"][1]) for r in ROLES)
    drop_wrong = max(abs(D5_SENS[r][f"bỏ {N_PILOT} câu thử"][3] - D5_SENS[r]["cách chính"][3]) for r in ROLES)
    assert drop_rate < 0.005 and drop_wrong < 0.004
    assert f"Bỏ ${N_PILOT}$ câu thử thì tỉ lệ trả lời đổi không quá $0{{,}}005$ và tỉ lệ trả lời sai đổi không quá $0{{,}}004$" in flat
    for r in ROLES:
        main, raw = D5_SENS[r]["cách chính"], D5_SENS[r]["không lọc lượt khối thấp"]
        assert main[0] == N_TEST and D5_SENS[r][f"bỏ {N_PILOT} câu thử"][0] == N - N_PILOT - round((N - N_PILOT) / 2)
        assert round(main[1], 4) == round(raw[1], 4) and round(main[3], 4) == round(raw[3], 4)
        assert main[1:] == (D5_RULE[(r, ALPHA, 1)][1][0], D5_RULE[(r, ALPHA, 1)][2][0], D5_RULE[(r, ALPHA, 1)][5][0])
    assert "cả hai không đổi tới chữ số thứ tư" in flat
