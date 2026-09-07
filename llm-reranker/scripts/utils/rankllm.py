import copy
import re
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Dict, List, Tuple, Union
from tqdm import tqdm
import numpy as np

from utils.result import RankingExecInfo, Result
ALPH_START_IDX = ord('A')-1

b_ij = [[12.13003396, 16.57824934, 18.20996085, 19.03855307, 19.96406468,
        20.06823199, 19.93421708, 19.57138663, 19.9044586 , 19.94415636,
        20.24701357, 21.02607233, 21.29018522, 21.9876869 , 21.8483723 ,
        22.74277917, 23.00701714, 23.44116268, 24.09348271, 24.11381722],
       [16.32653061, 15.38935057, 17.44439599, 18.53224611, 19.4193611 ,
        19.71803214, 19.37608991, 19.62130874, 19.65408805, 19.74723539,
        20.43735949, 20.39567612, 21.11263591, 21.36523876, 21.32423499,
        22.53013405, 22.42403857, 22.90950745, 23.3890773 , 23.94062724],
       [18.00504141, 17.56697409, 17.1998624 , 18.28487841, 19.26411096,
        19.25483778, 19.20122888, 19.45714564, 19.11680367, 19.2159877 ,
        19.81767737, 20.06823199, 20.4624514 , 21.04820038, 21.57264589,
        21.66377816, 22.36636099, 23.19916483, 22.94104152, 23.55990105],
       [19.51219512, 18.68111339, 18.18016544, 17.64602082, 18.53396349,
        19.23076923, 19.67148618, 19.83733386, 19.31247586, 19.20676078,
        19.13326318, 19.76870614, 19.83733386, 20.59732235, 21.03049422,
        21.71081198, 21.83644503, 22.30649119, 22.94104152, 23.32905634],
       [20.11870033, 19.16810427, 19.00959985, 18.49283403, 18.01152738,
        18.83948757, 19.3723363 , 19.33488012, 19.42879347, 19.40052381,
        18.90716582, 19.27710843, 20.02002002, 20.36867298, 20.90519494,
        21.21565715, 21.60060482, 22.61420172, 22.76867031, 23.10803004],
       [20.68252327, 19.9940018 , 19.63286542, 19.38548028, 18.96993266,
        18.79345988, 19.55607705, 19.59055735, 19.67535662, 19.28082522,
        19.24001924, 18.67413632, 19.35171746, 19.63864886, 20.1511335 ,
        20.6291903 , 21.76515399, 21.52620816, 22.40394309, 22.19016975],
       [21.24269782, 20.4855065 , 20.0060018 , 19.71220185, 19.66761727,
        19.10949742, 19.44201419, 19.68116512, 19.87676406, 19.66181675,
        19.1369247 , 18.84126236, 18.39249586, 19.15341889, 19.79218209,
        20.18163471, 20.6164313 , 21.47535703, 22.07992934, 22.49212776],
       [21.14164905, 20.31075454, 19.990005  , 19.93223042, 19.48747929,
        19.34423058, 19.88862371, 19.52552963, 20.1511335 , 20.13895882,
        19.82357022, 18.68285848, 18.50309927, 18.8430375 , 19.34235977,
        20.11870033, 20.76627557, 20.94898921, 21.85553491, 22.05071665],
       [20.64835846, 20.99517111, 20.69536424, 20.2020202 , 19.98401279,
        19.8000198 , 19.52552963, 19.6772924 , 19.98201619, 20.42275094,
        20.0080032 , 19.58288456, 18.37728567, 18.69158879, 19.20307249,
        19.09672491, 20.04409701, 20.85940759, 21.31060202, 21.56334232],
       [21.14164905, 20.73183373, 20.58884085, 20.56132415, 20.20406102,
        19.44012442, 20.1999798 , 20.16332292, 20.04811548, 19.86689182,
        20.22244692, 20.07226014, 18.81644557, 18.37559721, 18.6601978 ,
        19.14425194, 19.74723539, 20.30044661, 20.80515968, 21.55869354],
       [21.10595188, 21.2472113 , 21.04598548, 20.54231717, 20.38320424,
        20.59308072, 20.09242516, 19.83930166, 20.04811548, 19.88269212,
        20.24086631, 20.22449186, 19.9880072 , 18.7248385 , 18.29491401,
        18.1933958 , 19.04761905, 19.37796725, 20.55709734, 21.39952921],
       [21.10149821, 20.64196512, 20.6462269 , 20.33140185, 20.41232905,
        20.81165453, 20.2020202 , 20.43735949, 20.21631457, 20.37489813,
        20.03807234, 20.0762899 , 20.42275094, 19.20307249, 18.1900864 ,
        18.1900864 , 18.34525775, 19.52552963, 20.39151713, 21.24946876],
       [21.55869354, 20.77706212, 20.71465562, 20.80732418, 20.53809817,
        20.56132415, 20.39151713, 20.34174125, 20.09444389, 20.40399918,
        20.4792136 , 20.46873401, 20.2020202 , 19.46850969, 18.64106627,
        17.91633074, 18.05217077, 18.62370798, 19.98401279, 20.95996646],
       [21.88423241, 21.14388413, 21.02607233, 21.07037505, 20.64196512,
        20.44780697, 20.57613169, 19.98401279, 20.7017907 , 20.11060835,
        20.4792136 , 20.62280883, 20.40608101, 20.71465562, 19.41559072,
        18.00828381, 17.45657677, 17.90510295, 18.68285848, 20.13085053],
       [21.73440556, 21.38351331, 21.33333333, 21.33788542, 20.43735949,
        20.52545156, 20.33760423, 20.62068254, 19.78043715, 20.26342452,
        20.46663938, 20.28191867, 20.94460153, 20.68680182, 20.09242516,
        18.44678104, 17.52848379, 17.37468508, 18.32172957, 19.66568338],
       [21.93463479, 21.7320439 , 21.27433252, 21.46383344, 20.99737533,
        20.54020746, 20.45617265, 20.85723225, 20.08032129, 20.33140185,
        20.07830539, 20.25521572, 20.59308072, 20.34587996, 20.71894748,
        19.51790768, 17.54385965, 16.75743611, 17.26519337, 19.34423058],
       [21.6778669 , 21.38808684, 21.18868524, 20.75765439, 20.92487968,
        20.49180328, 20.46873401, 20.29426687, 20.18367141, 20.55921053,
        20.65688907, 20.65475576, 20.48340844, 20.4624514 , 20.55921053,
        20.96436059, 18.96273822, 16.66527789, 16.41362331, 18.40942563],
       [21.92742024, 21.56566746, 20.9117524 , 20.82032063, 20.99517111,
        21.21115707, 20.4624514 , 20.40816327, 20.54653791, 20.22244692,
        20.51492461, 20.25316456, 20.36245164, 20.18774604, 20.45408059,
        20.66542674, 20.86375965, 17.40492559, 15.68873549, 17.17032967],
       [21.87705097, 22.18278616, 21.41556912, 21.48227712, 21.06149958,
        20.78569944, 20.42066571, 20.68038466, 20.81165453, 20.39151713,
        20.0120072 , 20.51282051, 20.71036554, 20.65688907, 20.42066571,
        20.4792136 , 20.4248366 , 20.71465562, 14.94880036, 14.57407272],
       [21.99494116, 21.63331531, 21.36752137, 20.89209234, 20.84201751,
        20.98635887, 20.63557573, 20.27369488, 20.57613169, 20.78353944,
        20.32520325, 20.71680133, 20.50651082, 20.40191778, 20.50861362,
        20.69964811, 20.55921053, 20.7253886 , 20.55076038, 11.67610485]]

b_ij = [[12.27144435, 16.74480911, 18.03589142, 19.40428835, 19.63864886,
        19.64636542, 18.95195679, 18.00180018, 18.10118563, 19.09854851,
        19.97203915, 20.32520325, 21.09037225, 22.19016975, 22.65518804,
        23.72760707, 24.23361202, 25.52648373, 26.04845012, 26.87810778],
       [16.57000829, 15.24274064, 17.10278775, 18.75820672, 19.19938562,
        19.37608991, 19.08396947, 18.53568119, 18.17190623, 18.95016108,
        18.97173212, 20.02603384, 20.38320424, 21.16626098, 22.26675573,
        23.3426704 , 24.49179525, 25.02189416, 25.47446185, 26.54632333],
       [18.39249586, 17.65536723, 17.1718039 , 18.27819411, 18.95554924,
        19.30129319, 19.03674091, 18.58390634, 18.17025529, 18.125793  ,
        18.28989483, 19.25298421, 19.52552963, 21.21790791, 21.81262951,
        22.49465752, 23.4521576 , 24.87562189, 25.69043031, 26.37826431],
       [19.51029168, 18.24817518, 18.47575058, 17.93078716, 18.93222264,
        19.22707172, 19.68310206, 19.57521777, 18.387423  , 17.60873393,
        17.8619273 , 18.76348626, 19.37046005, 19.9880072 , 21.26528442,
        22.24941595, 23.74450908, 23.81235861, 24.91901321, 25.6344527 ],
       [19.93024415, 19.53888238, 18.48258017, 18.11266075, 18.4501845 ,
        19.04943328, 19.19201612, 19.55416504, 18.91431814, 18.34694065,
        17.87469836, 18.03914494, 19.13326318, 19.95609659, 20.89209234,
        22.03128442, 22.6963232 , 23.92916966, 24.78314746, 25.76987502],
       [20.68680182, 19.74723539, 19.62708538, 19.08396947, 18.9000189 ,
        19.33114247, 19.54843124, 20.31694433, 19.64250638, 19.05487805,
        17.88109075, 17.91793585, 18.21327748, 18.86080724, 19.64443571,
        20.87029114, 22.03128442, 22.90950745, 23.84074383, 25.12562814],
       [21.02828304, 20.17145739, 20.0060018 , 19.44957697, 19.25854598,
        19.33861922, 19.18465228, 20.05213555, 20.27780594, 19.3236715 ,
        18.5373992 , 17.54385965, 17.82848993, 18.34021091, 19.10037246,
        20.26137169, 21.39037433, 23.11337109, 24.05580948, 25.0501002 ],
       [20.89864159, 20.05816869, 20.10858637, 19.37796725, 19.46093218,
        19.72386588, 19.66568338, 19.86491855, 20.47711682, 20.28809089,
        19.2566917 , 18.12415043, 17.58860259, 17.96945193, 18.63759202,
        19.896538  , 21.44312212, 22.1680337 , 23.02820956, 24.47081855],
       [20.5655527 , 21.12155455, 20.2122284 , 19.88071571, 20.        ,
        19.91635132, 19.85900109, 20.2020202 , 20.19386107, 20.46454518,
        20.22653722, 19.12411551, 17.81419792, 17.45810056, 18.14223512,
        19.12045889, 19.82750074, 21.44772118, 22.65518804, 23.78686965],
       [21.18419659, 20.49390306, 20.75334648, 20.26342452, 20.54442732,
        20.10050251, 20.13287699, 20.11263073, 20.2757502 , 20.38528183,
        20.74043348, 19.83733386, 18.40942563, 17.29505361, 17.31901628,
        18.24151769, 19.45903872, 20.72109407, 22.16557686, 23.70510845],
       [21.98285337, 20.77490392, 21.18419659, 20.57613169, 20.19386107,
        19.91040319, 19.96805112, 20.32933523, 20.46873401, 20.79218214,
        21.11040743, 20.82682495, 19.74528581, 17.69128704, 17.1188907 ,
        17.43983258, 18.28320687, 19.60207782, 21.24495432, 22.98058141],
       [20.75334648, 20.32520325, 20.63983488, 20.95996646, 20.6462269 ,
        20.30044661, 20.89209234, 20.72753653, 20.80083203, 21.28791911,
        21.19093028, 21.26980751, 20.55076038, 18.60811314, 16.94628029,
        16.53712585, 17.41705129, 18.93043067, 20.89864159, 23.02820956],
       [21.45692522, 21.14611969, 20.9314495 , 20.62493555, 20.28397566,
        20.47082907, 20.25521572, 20.88772846, 20.73183373, 20.56132415,
        21.38579983, 21.55636991, 21.28112364, 19.55034213, 17.57778168,
        16.43115347, 16.65417603, 18.1967064 , 20.47711682, 22.36886254],
       [21.79836512, 21.48920168, 21.15059222, 21.13941444, 20.92487968,
        20.40191778, 20.78353944, 20.66115702, 20.94898921, 21.35611319,
        21.32196162, 21.42933676, 21.74385736, 21.58428664, 18.90716582,
        16.66111296, 15.90204341, 16.39344262, 18.13401034, 21.14164905],
       [21.64736443, 21.77226214, 21.6755175 , 21.36980447, 20.77274616,
        20.81165453, 20.57613169, 20.69536424, 21.13271344, 21.10372481,
        21.30152306, 21.34927412, 21.56334232, 22.43409983, 20.81382038,
        17.70538244, 15.38579891, 15.67766716, 17.19394773, 19.63479285],
       [22.18524681, 21.54475924, 21.38579983, 21.03491796, 21.21565715,
        20.55287226, 20.35002035, 20.30869212, 20.37697402, 20.70822116,
        21.13941444, 21.37208805, 21.893815  , 21.77700348, 21.85314685,
        20.1999798 , 16.26809826, 14.85884101, 16.35456701, 19.30315607],
       [21.74385736, 21.56101768, 21.2585034 , 20.72753653, 20.85723225,
        20.38112708, 20.59308072, 20.41649653, 20.99517111, 20.80515968,
        21.15059222, 21.39952921, 21.486893  , 22.2098834 , 22.40394309,
        21.81738846, 18.69158879, 14.48121063, 14.74926254, 17.95332136],
       [21.51694459, 21.83167776, 20.92487968, 21.16850127, 20.65902283,
        20.59944382, 20.97315436, 20.70822116, 20.95337873, 21.16850127,
        21.00178515, 21.39952921, 21.73913043, 21.2404418 , 22.37887434,
        22.37887434, 22.85714286, 16.38404194, 12.87995878, 15.24738888],
       [21.72496198, 22.25436742, 21.36752137, 21.43622722, 20.8855472 ,
        21.01281782, 20.98195552, 20.65262288, 20.86593636, 20.93364036,
        21.7817469 , 21.34927412, 21.549402  , 21.63799632, 22.02158115,
        22.22222222, 22.20248668, 22.44165171, 12.57940751, 11.98106991],
       [21.33788542, 22.1141088 , 21.71081198, 21.82214948, 20.9314495 ,
        20.9117524 , 20.75980901, 20.46873401, 21.29471891, 20.97095523,
        20.8833664 , 21.05484788, 21.35155333, 21.94666959, 22.37136465,
        22.03613927, 22.37386732, 22.50478227, 22.92789178,  8.46310088]]

def exp_logistic(x):
    return np.exp(1 / (1 + np.exp(-x)))

def debias(original_rank,response, new_probs, b_ij, start):
    new_reponse_dict = {}
    for rerank_pos, (response_id,  score) in enumerate(zip(response, new_probs)):
        retrieval_pos = original_rank.index(response_id)
        if retrieval_pos+start<=19:
            rescore = score * b_ij[retrieval_pos+start][rerank_pos]
        else:
            rescore = score * b_ij[retrieval_pos+start-20][rerank_pos]

        new_reponse_dict[response_id] = rescore

    return new_reponse_dict

def average_dicts(all_responses):
    final_response_dict = {}
    for respones in all_responses:
        print(respones)
        for key, val in respones.items():

            if key not in final_response_dict:
                final_response_dict[key] = []

            final_response_dict[key].append(val)
    
    return {index: max(values) for index, values in final_response_dict.items()}


class PromptMode(Enum):
    UNSPECIFIED = "unspecified"
    RANK_GPT = "rank_GPT"
    LRL = "LRL"

    def __str__(self):
        return self.value


class RankLLM(ABC):
    def __init__(
        self,
        model: str,
        context_size: int,
        prompt_mode: PromptMode,
        num_few_shot_examples: int,
    ) -> None:
        self._model = model
        self._context_size = context_size
        self._prompt_mode = prompt_mode
        self._num_few_shot_examples = num_few_shot_examples

    def max_tokens(self) -> int:
        """
        Returns the maximum number of tokens for a given model

        Returns:
            int: The maximum token count.
        """
        return self._context_size

    @abstractmethod
    def run_llm(self, prompt: Union[str, List[Dict[str, str]]]) -> Tuple[str, int, dict]:
        """
        Abstract method to run the target language model with a passed in prompt.

        Args:
            prompt (Union[str, List[Dict[str, str]]]): The prompt to be processed by the model.

        Returns:
            Tuple[str, int]: A tuple object containing the text response and the number of tokens in the response.
        """
        pass

    @abstractmethod
    def create_prompt_batched(
        self, results: List[Result], rank_start: int, rank_end: int, batch_size: int
    ) -> List[Tuple[Union[str, List[Dict[str, str]]], int]]:
        """
        Abstract method to create a batch of prompts based on the results and given ranking range.

        Args:
            results (List[Result]): The list of result objects containing data for prompt generation.
            rank_start (int): The starting rank for prompt generation.
            rank_end (int): The ending rank for prompt generation.

        Returns:
            Tuple[List[Union[str, List[Dict[str, str]]], List[int]]: A tuple object containing the list of generated prompts and the list of number of tokens in the generated prompts.
        """
        pass

    @abstractmethod
    def create_prompt(
        self, result: Result, rank_start: int, rank_end: int
    ) -> Tuple[Union[str, List[Dict[str, str]]], int]:
        """
        Abstract method to create a prompt based on the result and given ranking range.

        Args:
            result (Result): The result object containing data for prompt generation.
            rank_start (int): The starting rank for prompt generation.
            rank_end (int): The ending rank for prompt generation.

        Returns:
            Tuple[Union[str, List[Dict[str, str]]], int]: A tuple object containing the generated prompt and the number of tokens in the generated prompt.
        """
        pass

    @abstractmethod
    def get_num_tokens(self, prompt: Union[str, List[Dict[str, str]]]) -> int:
        """
        Abstract method to calculate the number of tokens contained in the given prompt.

        Args:
            prompt (Union[str, List[Dict[str, str]]]): The prompt for which to compute the token count for.

        Returns:
            int: The number of tokens in the given prompt.
        """
        pass

    @abstractmethod
    def cost_per_1k_token(self, input_token: bool) -> float:
        """
        Abstract method to calculate the cost per 1,000 tokens for the target language model.

        Args:
            input_token (bool): Flag to indicate if the cost is for input tokens or output tokens.

        Returns:
            float: The cost per 1,000 tokens.
        """
        pass

    @abstractmethod
    def num_output_tokens(self) -> int:
        """
        Abstract method to estimate the number of tokens in the model's output, constrained by max tokens for the target language model.

        Returns:
            int: The estimated number of output tokens.
        """
        pass

    def permutation_pipeline(
        self,
        result: Result,
        use_logits: bool,
        use_alpha: bool,
        rank_start: int,
        rank_end: int,
        logging: bool = False,
        logits_value: bool = False,
        debias: bool = False,
    ) -> Result:
        """
        Runs the permutation pipeline on the passed in result set within the passed in rank range.

        Args:
            result (Result): The result object to process.
            rank_start (int): The start index for ranking.
            rank_end (int): The end index for ranking.
            logging (bool, optional): Flag to enable logging of operations. Defaults to False.

        Returns:
            Result: The processed result object after applying permutation.
        """
        prompt, in_token_count = self.create_prompt(result, use_alpha, rank_start, rank_end)
        if logging:
            print(f"prompt: {prompt}\n")
        permutation, out_token_count, evaluatearr = self.run_llm(
            prompt, use_logits=use_logits, use_alpha=use_alpha, current_window_size=rank_end - rank_start
        )
        if logging:
            print(f"output: {permutation}")
        ranking_exec_info = RankingExecInfo(
            prompt, permutation, in_token_count, out_token_count
        )
        if result.ranking_exec_summary == None:
            result.ranking_exec_summary = []
        result.ranking_exec_summary.append(ranking_exec_info)
        # print("evaluatearr ", evaluatearr)
        if logits_value:
            result = self.receive_permutation_by_logits(result, permutation, rank_start, rank_end, use_alpha, evaluatearr, debias)
        else:
            result = self.receive_permutation(result, permutation, rank_start, rank_end, use_alpha)
        return result
    
    def permutation_pipeline_batched(
        self,
        results: List[Result],
        use_logits: bool,
        use_alpha: bool,
        rank_start: int,
        rank_end: int,
        logging: bool = False,
        logits_value: bool = False,
        debias: bool = False
    ) -> List[Result]:
        """
        Runs the permutation pipeline on the passed in result set within the passed in rank range for a batch of results.
        Args:
            results (List[Result]): The list of result objects to process.
            rank_start (int): The start index for ranking.
            rank_end (int): The end index for ranking.
            logging (bool, optional): Flag to enable logging of operations. Defaults to False.
        Returns:
            List[Result]: The processed list of result objects after applying permutation.
        """
        prompts = []
        prompts = self.create_prompt_batched(results, use_alpha, rank_start, rank_end, batch_size=32)
        batched_results = self.run_llm_batched([prompt for prompt, _ in prompts], use_logits=use_logits, use_alpha=use_alpha, current_window_size=rank_end - rank_start)
        #---------------------------------
        for index, (result, (prompt, in_token_count)) in enumerate(zip(results, prompts)):
            permutation, out_token_count, evaluatearr = batched_results[index]
            if logging:
                print(f"output: {permutation}")
            ranking_exec_info = RankingExecInfo(
                prompt, permutation, in_token_count, out_token_count
            )
            if result.ranking_exec_summary is None:
                result.ranking_exec_summary = []
            result.ranking_exec_summary.append(ranking_exec_info)

            if logits_value:
                result = self.receive_permutation_by_logits(result, permutation, rank_start, rank_end, use_alpha, evaluatearr, debias)
            else:
                result = self.receive_permutation(result, permutation, rank_start, rank_end, use_alpha)

        return results

    def sliding_windows(
        self,
        retrieved_result: Result,
        use_logits: bool,
        use_alpha: bool,
        rank_start: int,
        rank_end: int,
        window_size: int,
        step: int,
        logging: bool = False,
        logits_value: bool = False,
        debias: bool = False,

    ) -> Result:
        """
        Applies the sliding window algorithm to the reranking process.

        Args:
            retrieved_result (Result): The result object to process.
            rank_start (int): The start index for ranking.
            rank_end (int): The end index for ranking.
            window_size (int): The size of each sliding window.
            step (int): The step size for moving the window.
            logging (bool, optional): Flag to enable logging of operations. Defaults to False.

        Returns:
            Result: The result object after applying the sliding window technique.
        """
        rerank_result = copy.deepcopy(retrieved_result)
        end_pos = rank_end
        start_pos = rank_end - window_size
        # end_pos > rank_start ensures that the list is non-empty while allowing last window to be smaller than window_size
        # start_pos + step != rank_start prevents processing of redundant windows (e.g. 0-20, followed by 0-10)
        while end_pos > rank_start and start_pos + step != rank_start:
            start_pos = max(start_pos, rank_start)
            rerank_result = self.permutation_pipeline(
                rerank_result, use_logits, use_alpha, start_pos, end_pos, logging, logits_value, debias 
            )
            end_pos = end_pos - step
            start_pos = start_pos - step
        return rerank_result
    
    def sliding_windows_batched(
        self,
        retrieved_results: List[Result],
        use_logits: bool,
        use_alpha: bool,
        rank_start: int,
        rank_end: int,
        window_size: int,
        step: int,
        logging: bool = False,
        logits_value: bool = False,
        debias: bool = False
    ) -> List[Result]:
        """
        Applies the sliding window algorithm to the reranking process for a batch of result objects.
        Args:
            retrieved_results (List[Result]): The list of result objects to process.
            rank_start (int): The start index for ranking.
            rank_end (int): The end index for ranking.
            window_size (int): The size of each sliding window.
            step (int): The step size for moving the window.
            logging (bool, optional): Flag to enable logging of operations. Defaults to False.
        Returns:
            List[Result]: The list of result objects after applying the sliding window technique.
        """
        rerank_results = [copy.deepcopy(result) for result in retrieved_results]

        end_pos = rank_end
        start_pos = rank_end - window_size
        
        # end_pos > rank_start ensures that the list is non-empty while allowing last window to be smaller than window_size
        # start_pos + step != rank_start prevents processing of redundant windows (e.g. 0-20, followed by 0-10)
        while end_pos > rank_start and start_pos + step != rank_start:
            start_pos = max(start_pos, rank_start)
            rerank_results = self.permutation_pipeline_batched(
                rerank_results, use_logits, use_alpha, start_pos, end_pos, logging, logits_value, debias
            )
            end_pos = end_pos - step
            start_pos = start_pos - step
        return rerank_results

    def get_ranking_cost_upperbound(
        self, num_q: int, rank_start: int, rank_end: int, window_size: int, step: int
    ) -> Tuple[float, int]:
        """
        Calculates the upper bound of the ranking cost for a given set of parameters.

        Args:
            num_q (int): The number of queries.
            rank_start (int): The start index for ranking.
            rank_end (int): The end index for ranking.
            window_size (int): The size of each sliding window.
            step (int): The step size for moving the window.

        Returns:
            Tuple[float, int]: A tuple object containing the cost and the total number of tokens used (input tokens + output tokens).
        """
        # For every prompt generated for every query assume the max context size is used.
        num_promt = (rank_end - rank_start - window_size) / step + 1
        input_token_count = (
            num_q * num_promt * (self._context_size - self.num_output_tokens())
        )
        output_token_count = num_q * num_promt * self.num_output_tokens()
        cost = (
            input_token_count * self.cost_per_1k_token(input_token=True)
            + output_token_count * self.cost_per_1k_token(input_token=False)
        ) / 1000.0
        return (cost, input_token_count + output_token_count)

    def get_ranking_cost(
        self,
        retrieved_results: List[Dict[str, Any]],
        rank_start: int,
        rank_end: int,
        window_size: int,
        step: int,
    ) -> Tuple[float, int]:
        """
        Calculates the ranking cost based on actual token counts from generated prompts.

        Args:
            retrieved_results (List[Dict[str, Any]]): A list of retrieved results for processing.
            rank_start (int): The start index for ranking.
            rank_end (int): The end index for ranking.
            window_size (int): The size of each sliding window.
            step (int): The step size for moving the window.

        Returns:
            Tuple[float, int]: A tuple object containing the calculated cost and the total number of tokens used (input tokens + output tokens).
        """
        input_token_count = 0
        output_token_count = 0
        # Go through the retrieval result using the sliding window and count the number of tokens for generated prompts.
        # This is an estimated cost analysis since the actual prompts' length will depend on the ranking.
        for result in tqdm(retrieved_results):
            end_pos = rank_end
            start_pos = rank_end - window_size
            while start_pos >= rank_start:
                start_pos = max(start_pos, rank_start)
                prompt, _ = self.create_prompt(result, start_pos, end_pos)
                input_token_count += self.get_num_tokens(prompt)
                end_pos = end_pos - step
                start_pos = start_pos - step
                output_token_count += self.num_output_tokens()
        cost = (
            input_token_count * self.cost_per_1k_token(input_token=True)
            + output_token_count * self.cost_per_1k_token(input_token=False)
        ) / 1000.0
        return (cost, input_token_count + output_token_count)

    def _clean_response(self, response: str, use_alpha: bool) -> str:
        new_response = ""
        if use_alpha:
            for c in response:
                if not c.isalpha():
                    new_response += " "
                else:
                    new_response += str(ord(c) - ALPH_START_IDX)
            new_response = new_response.strip()
        else:
            for c in response:
                if not c.isdigit():
                    new_response += " "
                else:
                    new_response += c
            new_response = new_response.strip()
            
        return new_response

    def _remove_duplicate(self, response: List[int]) -> List[int]:
        new_response = []
        for c in response:
            if c not in new_response:
                new_response.append(c)
        return new_response

    def receive_permutation(
        self, result: Result, permutation: str, rank_start: int, rank_end: int, use_alpha: bool
    ) -> Result:
        """
        Processes and applies a permutation to the ranking results.

        This function takes a permutation string, representing the new order of items,
        and applies it to a subset of the ranking results. It adjusts the ranks and scores in the
        'result' object based on this permutation.

        Args:
            result (Result): The result object containing the initial ranking results.
            permutation (str): A string representing the new order of items.
                            Each item in the string should correspond to a rank in the results.
            rank_start (int): The starting index of the range in the results to which the permutation is applied.
            rank_end (int): The ending index of the range in the results to which the permutation is applied.

        Returns:
            Result: The updated result object with the new ranking order applied.

        Note:
            This function assumes that the permutation string is a sequence of integers separated by spaces.
            Each integer in the permutation string corresponds to a 1-based index in the ranking results.
            The function first normalizes these to 0-based indices, removes duplicates, and then reorders
            the items in the specified range of the 'result.hits' list according to the permutation.
            Items not mentioned in the permutation string remain in their original sequence but are moved after
            the permuted items.
        """

        response = self._clean_response(permutation, use_alpha)
        response = [int(x) - 1 for x in response.split()]
        response = self._remove_duplicate(response)
        cut_range = copy.deepcopy(result.hits[rank_start:rank_end])

        original_rank = [tt for tt in range(len(cut_range))]
        response = [ss for ss in response if ss in original_rank]
        response = response + [tt for tt in original_rank if tt not in response]

        for j, x in enumerate(response):
            result.hits[j + rank_start] = copy.deepcopy(cut_range[x])
            if "rank" in result.hits[j + rank_start]:
                result.hits[j + rank_start]["rank"] = cut_range[j]["rank"]
            if "score" in result.hits[j + rank_start]:
                result.hits[j + rank_start]["score"] = cut_range[j]["score"]
                
        return result

    def receive_permutation_by_logits(self,
        result: Result, permutation: str, rank_start: int, rank_end: int, use_alpha: bool, evaluatearr:dict, debaise: bool
    ) -> Result:
        response = self._clean_response(permutation, use_alpha)
        response = [int(x) - 1 for x in response.split()]
        response = self._remove_duplicate(response)
        cut_range = copy.deepcopy(result.hits[rank_start:rank_end])

        new_evaluatearr=self.convert_to_prob(evaluatearr)
        new_probs = sorted([val for val in new_evaluatearr.values()], reverse=True)
        
        original_rank = [tt for tt in range(len(cut_range))]
        response = [ss for ss in response if ss in original_rank]
        
        if debaise:
            new_reponse_dict = {}
            for rerank_pos, (response_id,  score) in enumerate(zip(response, new_probs)):
                retrieval_pos = original_rank.index(response_id)
                rescore = (score * b_ij[retrieval_pos][rerank_pos] * 0.1 + score)/2
                # rescore = score * b_ij[retrieval_pos][rerank_pos]
                new_reponse_dict[response_id] = rescore
            new_reponse = dict(sorted(new_reponse_dict.items(), key=lambda x:x[1], reverse=True)).keys()

            response = list(new_reponse) + [tt for tt in original_rank if tt not in response]
        else:
            response = response + [tt for tt in original_rank if tt not in response]

        for j, x in enumerate(response):
            result.hits[j + rank_start] = copy.deepcopy(cut_range[x])
            if "score" in result.hits[j + rank_start]:
                result.hits[j + rank_start]["score"] = cut_range[j]["score"]
                # result.hits[j + rank_start]["score"] = val
        return result

    # def receive_permutation_by_logits(self,
    #     result: Result, permutation: str, rank_start: int, rank_end: int, use_alpha: bool, evaluatearr:dict, debaise: bool
    # ) -> Result:
    #     response = self._clean_response(permutation, use_alpha)
    #     response = [int(x) - 1 for x in response.split()]
    #     response = self._remove_duplicate(response)
    #     cut_range = copy.deepcopy(result.hits[rank_start:rank_end])

    #     new_evaluatearr=self.convert_to_prob(evaluatearr)
    #     new_probs = sorted([val for val in new_evaluatearr.values()], reverse=True)
        
    #     prob_counter=0.05
    #     if len(new_probs)<20:
    #         add = 20 - len(new_probs)
    #         min_val = min(new_probs)
    #         for i in range(add):
    #             new_val = min_val * (1 - prob_counter)
    #             new_probs.append(new_val)
    #             prob_counter+=0.05
        
    #     original_rank = [tt for tt in range(len(cut_range))]
    #     response = [ss for ss in response if ss in original_rank]
    #     response = response + [tt for tt in original_rank if tt not in response]
        
    #     if debaise:
    #         new_reponse_dict = {}
    #         for rerank_pos, (response_id,  score) in enumerate(zip(response, new_probs)):
    #             retrieval_pos = original_rank.index(response_id)
    #             rescore = (score * b_ij[retrieval_pos][rerank_pos] + score)/2
    #             # rescore = score * b_ij[retrieval_pos][rerank_pos]

    #             new_reponse_dict[response_id] = rescore
    #         new_reponse = dict(sorted(new_reponse_dict.items(), key=lambda x:x[1], reverse=True)).keys()
    #         new_values = dict(sorted(new_reponse_dict.items(), key=lambda x:x[1], reverse=True)).values()

    #     for j, (x, val) in enumerate(zip(new_reponse, new_values)):
    #         result.hits[j + rank_start] = copy.deepcopy(cut_range[x])
    #         if "score" in result.hits[j + rank_start]:
    #             result.hits[j + rank_start]["score"] = cut_range[j]["score"]
    #             # result.hits[j + rank_start]["score"] = val
    #     return result


    # def receive_permutation_by_logits(self,
    #     result: Result, permutation: str, rank_start: int, rank_end: int, use_alpha: bool, evaluatearr:dict
    # ) -> Result:
    #     response = self._clean_response(permutation, use_alpha)
    #     response = [int(x) - 1 for x in response.split()]
    #     response = self._remove_duplicate(response)
    #     cut_range = copy.deepcopy(result.hits[rank_start:rank_end])

    #     new_evaluatearr=self.convert_to_prob(evaluatearr)
    #     # new_evaluatearr = evaluatearr
    #     # print("new_evaluatearr ", new_evaluatearr)
    #     # print("new_evaluatearr2 ", {chr(token_id): value for token_id, value in new_evaluatearr.items()})
    #     # print("new_evaluatearr3 ",  {ord(chr(token_id)) - ALPH_START_IDX : value for token_id, value in new_evaluatearr.items()})
    #     # print("cut_range ", len(cut_range), cut_range)

    #     prob_counter=0.1
    #     for input_pos, x in enumerate(cut_range):
    #         try:
    #             x['score'] = new_evaluatearr[input_pos+1]
    #         except KeyError:
    #             x['score'] = min(new_evaluatearr.values()) * (1 - prob_counter)
    #             prob_counter+=0.1

    #     original_rank = [tt for tt in range(len(cut_range))]
    #     response = [ss for ss in response if ss in original_rank]
    #     response = response + [tt for tt in original_rank if tt not in response]

    #     for j, x in enumerate(response):
    #         result.hits[j + rank_start] = copy.deepcopy(cut_range[x])
    #     return result


    # def _get_logits_single_digit(self, output: RequestOutput, use_alpha: bool = False, effective_location: int = 1, total: Tuple[int,int] = (1, 9)):
    #     logits = output.outputs[0].logprobs[effective_location]
    #     if use_alpha:
    #         evaluations = {ord(logit.decoded_token): logit.logprob for token_id, logit in logits.items() if len(logit.decoded_token) == 1 and 
    #                 logit.decoded_token.isalpha() and ALPH_START_IDX+1 <= ord(logit.decoded_token) <= ALPH_START_IDX+self._window_size}
    #         s = sorted([(x, y) for x, y in evaluations.items()], key=lambda x: -x[1])
    #         s = ">".join(["[" + chr(x) + "]" for (x, y) in s])
    #     return s, evaluations


    def convert_to_prob(self, evaluatearr) -> dict:
        probs = np.array(list(evaluatearr.values()))
        min_label = probs.min()
        shift_amount = 1 - min_label
        probs = probs + shift_amount

        output = {ord(chr(token_id)) - ALPH_START_IDX : value for token_id, value in zip(evaluatearr.keys(), probs)}
        return output

    # def convert_to_prob(self, evaluatearr) -> dict:
    #     candidate_logits = torch.tensor(list(evaluatearr.values())).to(torch.float32)
    #     probs = (
    #         torch.nn.functional.softmax(
    #             candidate_logits,
    #             dim=0,
    #         )
    #         .detach()
    #         .cpu()
    #         .numpy()
    #     )
    #     output = {ord(chr(token_id)) - ALPH_START_IDX : value * 10000000 for token_id, value in zip(evaluatearr.keys(), probs)}
    #     return output

    def _replace_number(self, s: str, use_alpha) -> str:
        if use_alpha:
            return re.sub(r"\[([A-z]+)\]", r"(\1)", s)
        else:
            return re.sub(r"\[(\d+)\]", r"(\1)", s)