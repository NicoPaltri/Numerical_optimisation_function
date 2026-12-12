function [q,status] = experimental_order(stepnorm,xscale)
% Lab notes (53), using successive accepted-step norms as error proxies.
% Require three mutually consistent local estimates in the terminal window.
q = NaN;
s = stepnorm(:);
if numel(s)<5
    status = "short history"; return
end
s = s(end-4:end);
if any(~isfinite(s)) || any(s<=32*eps(max(1,xscale)))
    status = "roundoff or zero step"; return
end
ratios = diff(log(s));
if any(ratios >= -sqrt(eps))
    status = "no contracting terminal window"; return
end
orders = ratios(2:end)./ratios(1:end-1);
candidate = median(orders);
if max(abs(orders-candidate)) > 0.2*candidate
    status = "inconsistent terminal orders"; return
end
q = candidate;
status = "estimated";
end
