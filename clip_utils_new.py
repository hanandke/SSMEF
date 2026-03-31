# clip_utils_new.py
# 可学习的提示嵌入 + 比值损失

from transformers import CLIPProcessor, CLIPModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

# 加载本地CLIP模型
clip_model = CLIPModel.from_pretrained("/home/wxk/model").cuda().eval()
clip_processor = CLIPProcessor.from_pretrained("/home/wxk/model")

# 冻结 CLIP 模型参数
for para in clip_model.parameters():
    para.requires_grad = False


class LearnablePrompts(nn.Module):
    """可学习的提示嵌入 - 使用简化的方法"""
    def __init__(self, prompts, initial_texts=None):
        """
        prompts: 提示文本列表（用于 tokenization）
        initial_texts: 初始文本列表（可选，用于初始化嵌入）
        """
        super(LearnablePrompts, self).__init__()
        
        # 保存 tokenized prompts
        tokenized = clip_processor(
            text=prompts, 
            return_tensors="pt", 
            padding=True
        )
        self.register_buffer('input_ids', tokenized['input_ids'].cuda())
        self.register_buffer('attention_mask', tokenized['attention_mask'].cuda())
        
        # 获取嵌入维度
        embed_dim = clip_model.text_model.config.hidden_size
        
        if initial_texts is not None:
            # 使用给定文本的嵌入初始化
            with torch.no_grad():
                init_embeds = clip_model.text_model.embeddings.token_embedding(self.input_ids)
            self.embedding_prompt = nn.Parameter(init_embeds.clone()).cuda()
        else:
            # 随机初始化
            n_prompts = len(prompts)
            max_length = self.input_ids.shape[1]
            self.embedding_prompt = nn.Parameter(
                torch.randn(n_prompts, max_length, embed_dim).cuda() * 0.02
            )
    
    def forward(self, image_features):
        """
        计算图像与提示的相似度
        image_features: [batch_size, feature_dim]
        返回: 平均相似度得分（原始余弦相似度，范围 [-1, 1]）
        """
        # 使用自定义嵌入 + CLIP 的文本编码器
        # 需要手动构建文本特征
        
        # 1. 添加 position embedding
        seq_length = self.embedding_prompt.shape[1]
        position_ids = torch.arange(seq_length, device=self.embedding_prompt.device).unsqueeze(0)
        position_embeddings = clip_model.text_model.embeddings.position_embedding(position_ids)
        
        # 2. 嵌入 = token embedding + position embedding
        hidden_states = self.embedding_prompt + position_embeddings
        
        # 3. 构建 4D causal attention mask
        batch_size = self.embedding_prompt.shape[0]
        # Causal mask: 下三角矩阵
        causal_attention_mask = torch.triu(
            torch.ones(seq_length, seq_length, device=self.embedding_prompt.device) * -1e4,
            diagonal=1
        )
        causal_attention_mask = causal_attention_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq, seq)
        
        # Padding mask: 扩展到 4D
        attention_mask = self.attention_mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, seq)
        attention_mask = (1.0 - attention_mask.float()) * -1e4  # 0 -> -inf, 1 -> 0
        
        # 合并 causal mask 和 padding mask
        combined_attention_mask = causal_attention_mask + attention_mask
        
        # 4. 通过 transformer encoder
        encoder_outputs = clip_model.text_model.encoder(
            inputs_embeds=hidden_states,
            attention_mask=combined_attention_mask,
            return_dict=True
        )
        
        # 5. Final layer norm
        last_hidden_state = clip_model.text_model.final_layer_norm(encoder_outputs.last_hidden_state)
        
        # 6. 取 EOS token 位置的输出 (最后一个 token)
        # EOS 位置 = attention_mask.sum(dim=-1) - 1
        eos_pos = self.attention_mask.sum(dim=-1) - 1
        text_features = last_hidden_state[torch.arange(batch_size), eos_pos]
        
        # 7. 投影到共享空间（text_projection 是 Linear 层）
        text_features = clip_model.text_projection(text_features)
        
        # 归一化
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        # 计算原始余弦相似度，范围 [-1, 1]
        similarity = (image_features @ text_features.T).squeeze()  # [batch_size]
        
        # 返回平均相似度
        score = similarity.mean()
        return score


def get_image_features(images):
    """
    提取图像的 CLIP 特征
    images: PIL Image 或 tensor 列表
    返回: 图像特征列表
    """
    if not isinstance(images, list):
        images = [images]
    
    features = []
    for img in images:
        inputs = clip_processor(images=img, return_tensors="pt")
        inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        
        with torch.no_grad():
            image_features = clip_model.get_image_features(**inputs)
        features.append(image_features)
    
    return torch.cat(features, dim=0)  # [batch_size, feature_dim]


class CLIPPromptLoss(nn.Module):
    """CLIP 提示损失模块（使用比值损失）"""
    def __init__(self, positive_desc, negative_desc, use_learnable=True):
        """
        positive_desc: 正向提示描述（字符串或列表）
        negative_desc: 负向提示描述（字符串或列表）
        use_learnable: 是否使用可学习的提示嵌入
        """
        super().__init__()
        
        self.use_learnable = use_learnable
        
        if isinstance(positive_desc, str):
            positive_desc = [positive_desc]
        if isinstance(negative_desc, str):
            negative_desc = [negative_desc]
        
        # 保存原始描述（用于固定提示模式）
        self.positive_desc = positive_desc
        self.negative_desc = negative_desc
        
        if use_learnable:
            # 可学习的提示
            self.positive_prompts = LearnablePrompts(positive_desc, positive_desc)
            self.negative_prompts = LearnablePrompts(negative_desc, negative_desc)
    
    def forward(self, images):
        """
        计算组合损失：
        1. 比值损失：neg / pos（要小）
        2. 正向约束：-pos（要大，即 -pos 要小）
        3. 负向约束：neg（要小）
        
        目标：同时保证 pos 高、neg 低、比值小
        """
        # 提取图像特征
        image_features = get_image_features(images)
        
        if self.use_learnable:
            # 使用可学习提示
            pos_score = self.positive_prompts(image_features)
            neg_score = self.negative_prompts(image_features)
        else:
            # 使用固定提示（传统方式）
            pos_score = self._compute_similarity(images, self.positive_desc)
            neg_score = self._compute_similarity(images, self.negative_desc)
        
        # 组合损失（相似度范围 [-1, 1]）
        # 1. 差值损失：希望 pos > neg，即 (neg - pos) < 0
        margin_loss = neg_score - pos_score  # 越小越好（负数最好）
        
        # 2. 正向约束：鼓励 pos 接近 1
        pos_constraint = 1 - pos_score  # pos 越接近 1，损失越小
        
        # 3. 负向约束：鼓励 neg 接近 -1
        neg_constraint = neg_score + 1  # neg 越接近 -1，损失越小
        
        # 组合（可调整权重）
        alpha = 1.0   # 差值权重
        beta = 0.5    # 正向约束权重
        gamma = 0.5   # 负向约束权重
        
        # 使用 ReLU 确保差值损失只在 neg > pos 时惩罚
        loss = alpha * torch.relu(margin_loss) + beta * pos_constraint + gamma * neg_constraint
        
        return loss, pos_score.item(), neg_score.item()
    
    def _compute_similarity(self, images, prompts):
        """计算图像与固定提示的相似度（原始余弦相似度，范围 [-1, 1]）"""
        scores = []
        for img in images if isinstance(images, list) else [images]:
            inputs = clip_processor(text=prompts, images=img, return_tensors="pt", padding=True)
            inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            
            with torch.no_grad():
                # 获取图像和文本特征
                img_feat = clip_model.get_image_features(pixel_values=inputs["pixel_values"])
                txt_feat = clip_model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
                
                # 归一化
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                
                # 计算余弦相似度，范围 [-1, 1]
                sim = (img_feat @ txt_feat.T).squeeze()
                scores.append(sim.item())
        
        return torch.tensor(sum(scores) / len(scores)).cuda()


# ============ 兼容旧接口的函数（用于消融实验）============

def clip_score(fused_img, prompt_pairs):
    """
    传统方式：计算正负提示的相似度
    输出: [pos1, neg1, pos2, neg2, pos3, neg3]
    """
    all_scores = []
    for p1, p2 in prompt_pairs:
        inputs = clip_processor(images=fused_img, text=[p1, p2], return_tensors="pt", padding=True)
        for k in inputs:
            if isinstance(inputs[k], torch.Tensor):
                inputs[k] = inputs[k].cuda()
        with torch.no_grad():
            img_feat = clip_model.get_image_features(pixel_values=inputs["pixel_values"])
            txt_feat = clip_model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            sim = (img_feat @ txt_feat.T).squeeze()
            all_scores.extend(sim.tolist())
    return all_scores


def clip_score_positive(fused_img, positive_prompts):
    """只使用正向提示"""
    scores = []
    for prompt in positive_prompts:
        inputs = clip_processor(images=fused_img, text=[prompt], return_tensors="pt", padding=True)
        for k in inputs:
            if isinstance(inputs[k], torch.Tensor):
                inputs[k] = inputs[k].cuda()
        with torch.no_grad():
            img_feat = clip_model.get_image_features(pixel_values=inputs["pixel_values"])
            txt_feat = clip_model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            sim = (img_feat @ txt_feat.T).squeeze()
            scores.append(sim.item())
    return scores


def clip_score_negative(fused_img, negative_prompts):
    """只使用负向提示"""
    scores = []
    for prompt in negative_prompts:
        inputs = clip_processor(images=fused_img, text=[prompt], return_tensors="pt", padding=True)
        for k in inputs:
            if isinstance(inputs[k], torch.Tensor):
                inputs[k] = inputs[k].cuda()
        with torch.no_grad():
            img_feat = clip_model.get_image_features(pixel_values=inputs["pixel_values"])
            txt_feat = clip_model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            sim = (img_feat @ txt_feat.T).squeeze()
            scores.append(sim.item())
    return scores
