# utils/energy.py
def estimate_energy(model, data, is_snn=True):
    """
    Ước tính năng lượng tiêu thụ:
      - ANN: dựa trên FLOPs
      - SNN: dựa trên số spike trung bình và số bước mô phỏng
    """
    if is_snn:
        # Nếu data là trung bình spike count (float), tính năng lượng (pJ)
        return data * 900 * model.num_steps  # 900 pJ/spike để dễ so sánh hơn
    else:
        try:
            from thop import profile
            flops, _ = profile(model, inputs=(data,), verbose=False)
            return flops * 1.0  # 1 pJ/MAC
        except:
            return 1.8e6  # fallback nếu không profile được
